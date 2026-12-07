#!/usr/bin/env python3
"""
parse.py - turn a directory of gem5 runs into tidy CSV files.

Reads every results/<name>/stats.txt, recovers the configuration from the
directory name, and writes:

  summary.csv     one row per run, curated columns, plus derived metrics
                  (speedup and parallel efficiency against the 1-thread run,
                  and coherence traffic normalised per thousand instructions)

  ruby_long.csv   long format, one row per (run, statistic). Every Ruby
                  statistic is here, so when you later decide you want a
                  counter you did not think of, you do not have to re-run
                  anything. Pivot it in pandas.

Usage:
    source ~/csc5300/project/env.sh
    python3 parse.py
    python3 parse.py --results ~/csc5300/project/results-large \\
                     --out ~/csc5300/project/large
"""

import argparse
import os
import re
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas is missing. Run: source ~/csc5300/project/env.sh")

PROJ = Path(os.environ.get("PROJ_ROOT", Path.home() / "csc5300/project"))

# Directory names look like  fft_t8_mesh_stock
DIRNAME = re.compile(r"^(?P<workload>[^_]+)_t(?P<threads>\d+)_"
                     r"(?P<topology>[^_]+)_(?P<protocol>.+)$")

# A stats.txt line is:  name  value  <trailing junk>
# The trailing part varies: sometimes a "# comment", sometimes "(Unspecified)",
# sometimes nothing. Distribution rows have a "|" where the value would be, and
# those fail the float conversion below and are skipped, which is what we want
# since they are not scalars.
STATLINE = re.compile(r"^(?P<name>\S+)\s+(?P<value>\S+)(?:\s+.*)?$")


def read_stats(path):
    """Parse stats.txt into {name: float}. Non-numeric rows are skipped."""
    stats = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("-"):
                continue
            m = STATLINE.match(line)
            if not m:
                continue
            try:
                stats[m.group("name")] = float(m.group("value"))
            except ValueError:
                continue
    return stats


def sum_matching(stats, pattern):
    """Add up every statistic whose name matches, e.g. all 16 cores."""
    rx = re.compile(pattern)
    total = 0.0
    found = False
    for name, value in stats.items():
        if rx.search(name):
            total += value
            found = True
    return total if found else float("nan")


def first_matching(stats, patterns):
    """Return the first statistic that exists, trying each pattern in turn.

    Stat names drift between gem5 releases, so rather than hard-coding one
    name we try the plausible spellings and take whichever is present.
    """
    for pattern in patterns:
        rx = re.compile(pattern)
        for name, value in stats.items():
            if rx.search(name):
                return value
    return float("nan")


def curated(stats):
    """The columns the paper actually needs."""
    return {
        "sim_seconds": stats.get("simSeconds", float("nan")),
        "sim_ticks": stats.get("simTicks", float("nan")),
        "sim_insts": stats.get("simInsts", float("nan")),
        "sim_ops": stats.get("simOps", float("nan")),
        "host_seconds": stats.get("hostSeconds", float("nan")),

        # Summed across all simulated cores.
        "cpu_cycles": sum_matching(stats, r"^system\.(switch_)?cpu\d*\.numCycles$"),

        # Coherence traffic on the interconnect.
        "pkts_injected": first_matching(stats, [
            r"^system\.ruby\.network\.packets_injected::total$",
            r"^system\.ruby\.network\.packets_injected$",
        ]),
        "pkts_received": first_matching(stats, [
            r"^system\.ruby\.network\.packets_received::total$",
        ]),
        "flits_injected": first_matching(stats, [
            r"^system\.ruby\.network\.flits_injected::total$",
        ]),
        "avg_packet_latency": first_matching(stats, [
            r"^system\.ruby\.network\.average_packet_latency$",
        ]),
        "avg_packet_queueing_latency": first_matching(stats, [
            r"^system\.ruby\.network\.average_packet_queueing_latency$",
        ]),
        "avg_hops": first_matching(stats, [
            r"^system\.ruby\.network\.average_hops$",
        ]),

        # Cache behaviour, summed over every L1 and L2 controller.
        "l1d_demand_misses": sum_matching(
            stats, r"l1_cntrl\d+\.L1Dcache\.m_demand_misses$"),
        "l1d_demand_hits": sum_matching(
            stats, r"l1_cntrl\d+\.L1Dcache\.m_demand_hits$"),
        "l2_demand_misses": sum_matching(
            stats, r"l2_cntrl\d+\.L2cache\.m_demand_misses$"),
        "l2_demand_hits": sum_matching(
            stats, r"l2_cntrl\d+\.L2cache\.m_demand_hits$"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(PROJ / "results"))
    ap.add_argument("--out", default=str(PROJ))
    args = ap.parse_args()

    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    long_rows = []
    skipped = []

    for d in sorted(results.iterdir()):
        if not d.is_dir():
            continue
        m = DIRNAME.match(d.name)
        if not m:
            continue
        stats_file = d / "stats.txt"
        if not stats_file.exists() or stats_file.stat().st_size == 0:
            skipped.append(d.name)
            continue

        stats = read_stats(stats_file)
        if not stats:
            skipped.append(d.name)
            continue

        cfg = {
            "run": d.name,
            "workload": m.group("workload"),
            "threads": int(m.group("threads")),
            "topology": m.group("topology"),
            "protocol": m.group("protocol"),
        }
        rows.append({**cfg, **curated(stats)})

        for name, value in stats.items():
            if "ruby" in name:
                long_rows.append({"run": d.name, "stat": name, "value": value})

    if not rows:
        sys.exit(f"no parsable runs found under {results}")

    df = pd.DataFrame(rows)

    # Traffic normalised by work done, so workloads of different sizes can be
    # compared on the same axis.
    df["pkts_per_kinst"] = df["pkts_injected"] / (df["sim_insts"] / 1000.0)

    # Speedup and efficiency, each measured against the single-thread run of
    # the SAME workload, topology and protocol.
    base = (df[df["threads"] == 1]
            .set_index(["workload", "topology", "protocol"])["sim_seconds"])

    def speedup(row):
        key = (row["workload"], row["topology"], row["protocol"])
        if key not in base.index:
            return float("nan")
        one = base.loc[key]
        if isinstance(one, pd.Series):
            one = one.iloc[0]
        return one / row["sim_seconds"] if row["sim_seconds"] else float("nan")

    df["speedup"] = df.apply(speedup, axis=1)
    df["efficiency"] = df["speedup"] / df["threads"]

    df = df.sort_values(["protocol", "workload", "topology", "threads"])

    summary_path = out / "summary.csv"
    long_path = out / "ruby_long.csv"
    df.to_csv(summary_path, index=False)
    pd.DataFrame(long_rows).to_csv(long_path, index=False)

    print(f"{len(df)} runs parsed")
    print(f"  {summary_path}")
    print(f"  {long_path}  ({len(long_rows)} statistics)")

    if skipped:
        print(f"\n{len(skipped)} directories had no usable stats.txt:")
        for name in skipped:
            print("  " + name)

    missing = [c for c in ("pkts_injected", "avg_packet_latency",
                           "l1d_demand_misses") if df[c].isna().all()]
    if missing:
        print("\nThese columns came back empty, so the statistic is spelled "
              "differently in your gem5 build:")
        for c in missing:
            print("  " + c)
        print("Find the real names with:  grep ruby results/<a run>/stats.txt | head -40")
        print("then fix the patterns in curated().")

    print("\nSanity checks worth doing before you trust any of this:")
    print("  speedup at 1 thread must be exactly 1.0")
    print("  mesh latency should exceed crossbar latency")
    print("  traffic should rise with thread count")


if __name__ == "__main__":
    main()
