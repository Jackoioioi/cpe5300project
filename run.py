#!/usr/bin/env python3
"""
run.py - sweep every configuration in the CSC 5300 experiment matrix.

Four axes: workload x thread count x topology x protocol.

Design decisions baked in here, each of which belongs in the paper's
methodology section:

  The simulated fabric is ALWAYS 16 nodes, 16 L2 banks and 16 directories,
  no matter how many threads the workload uses. Only the thread count varies.
  If the network shrank with the thread count you would be moving two
  variables at once and could not attribute any result to either.

  TimingSimpleCPU, not O3. O3 is far slower and 80 runs would not finish. An
  in-order core also exposes every cycle of coherence latency, which makes
  attribution clean, at the cost of making any improvement an optimistic
  bound. Say so in the paper.

  --access-backing-store is required: Ruby otherwise cannot service the
  functional memory reads that syscall emulation performs.

  Splash-3 gets -l6, telling it the cache line is 64 bytes. Its default of 16
  would make it pad data for the wrong line size and distort exactly the
  sharing behaviour this project measures.

  locktest divides a fixed total of 320,000 lock acquisitions among its
  threads, so every thread count does the same amount of useful work and
  speedup means something.

Usage:
    source ~/csc5300/project/env.sh
    python3 run.py --dry-run                 print the matrix, run nothing
    python3 run.py --jobs 6                  the whole sweep
    python3 run.py --jobs 6 --protocol stock one protocol arm
    python3 run.py --small --jobs 6          smaller inputs, for fast checks
    python3 run.py --workload locktest --threads 4

Finished runs are skipped on re-invocation, so an interrupted sweep resumes
where it left off. Pass --force to redo them.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Paths come from env.sh.
GEM5_ROOT = Path(os.environ.get("GEM5_ROOT", Path.home() / "csc5300/gem5"))
GEM5_SE = Path(os.environ.get("GEM5_SE", GEM5_ROOT / "configs/deprecated/example/se.py"))
SPLASH = Path(os.environ.get("SPLASH_ROOT", Path.home() / "csc5300/Splash-3"))
PROJ = Path(os.environ.get("PROJ_ROOT", Path.home() / "csc5300/project"))

# The fixed machine. Held constant across every run.
FABRIC_NODES = 16
MEM_SIZE = "1GB"
CPU_TYPE = "TimingSimpleCPU"
MESH_ROWS = 4

# Protocol arms. Each is a separate gem5 binary, because the coherence
# protocol is chosen at BUILD time, not run time.
#
# "stock" is a copy of the unmodified build, saved before any protocol edits:
#     cp build/X86_MESI_Two_Level/gem5.opt build/gem5-stock.opt
# "migratory" is the normal build path, which becomes the modified protocol
# once the SLICC changes are compiled in.
PROTOCOLS = {
    "stock": GEM5_ROOT / "build/gem5-stock.opt",
    "migratory": GEM5_ROOT / "build/X86_MESI_Two_Level/gem5.opt",
}

# Workloads. "args" are the sizes used for the reported results; "args_small"
# are quicker versions for checking that a protocol change works before
# committing to a long sweep.
#
# Constraints worth knowing before changing these:
#   FFT    2^m points; sqrt(2^m) must be >= thread count
#   LU     matrix size divisible by the block size
#   RADIX  key count divisible by the thread count
#   OCEAN  grid must be a power of two plus two (130, 258, 514, ...)
#   every Splash-3 kernel wants a power-of-two thread count
WORKLOADS = {
    "locktest": {
        "bin": PROJ / "microbench/locktest",
        "args": lambda p: f"{p} {320000 // p}",
        "args_small": lambda p: f"{p} {320000 // p}",
    },
    "fft": {
        "bin": SPLASH / "codes/kernels/fft/FFT",
        "args": lambda p: f"-m18 -p{p} -l6",
        "args_small": lambda p: f"-m16 -p{p} -l6",
    },
    "lu": {
        "bin": SPLASH / "codes/kernels/lu/contiguous_blocks/LU",
        "args": lambda p: f"-n512 -p{p} -b16",
        "args_small": lambda p: f"-n256 -p{p} -b16",
    },
    "radix": {
        "bin": SPLASH / "codes/kernels/radix/RADIX",
        "args": lambda p: f"-p{p} -n1048576 -r1024",
        "args_small": lambda p: f"-p{p} -n262144 -r1024",
    },
    "ocean": {
        "bin": SPLASH / "codes/apps/ocean/contiguous_partitions/OCEAN",
        "args": lambda p: f"-n258 -p{p}",
        "args_small": lambda p: f"-n130 -p{p}",
    },
}

THREAD_COUNTS = [1, 4, 8, 16]

TOPOLOGIES = {
    "crossbar": ["--topology=Crossbar"],
    "mesh": ["--topology=Mesh_XY", f"--mesh-rows={MESH_ROWS}"],
}


def build_command(binary, outdir, workload, threads, topology, small):
    """Assemble one gem5 invocation."""
    spec = WORKLOADS[workload]
    args = spec["args_small"](threads) if small else spec["args"](threads)
    return [
        str(binary),
        f"--outdir={outdir}",
        str(GEM5_SE),
        f"--cpu-type={CPU_TYPE}",
        f"--num-cpus={FABRIC_NODES}",
        f"--mem-size={MEM_SIZE}",
        "--ruby",
        "--access-backing-store",
        "--network=garnet",
        *TOPOLOGIES[topology],
        f"--num-l2caches={FABRIC_NODES}",
        f"--num-dirs={FABRIC_NODES}",
        "-c", str(spec["bin"]),
        # The = form matters: Splash-3 arguments start with a dash, and
        # argparse would otherwise read them as gem5's own flags.
        f"--options={args}",
    ]


def run_one(job, timeout, force, small):
    """Run a single configuration. Returns (name, status, seconds)."""
    name, binary, outdir, workload, threads, topology = job
    stats = outdir / "stats.txt"

    if stats.exists() and stats.stat().st_size > 0 and not force:
        return (name, "skipped", 0.0)

    outdir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(binary, outdir, workload, threads, topology, small)

    start = time.monotonic()
    try:
        with (outdir / "run.log").open("w") as log:
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            result = subprocess.run(
                cmd, cwd=str(GEM5_ROOT), stdout=log,
                stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return (name, "timeout", time.monotonic() - start)

    elapsed = time.monotonic() - start

    if result.returncode != 0:
        return (name, f"failed(rc={result.returncode})", elapsed)
    if not stats.exists() or stats.stat().st_size == 0:
        return (name, "no-stats", elapsed)
    return (name, "ok", elapsed)


def resolve_protocols(requested):
    """Pick the protocol arms to run, and refuse to mislabel results.

    A protocol explicitly asked for must exist. When none was asked for, arms
    whose binary has not been built yet are simply left out rather than
    stopping the sweep.
    """
    if requested:
        for name in requested:
            if name not in PROTOCOLS:
                sys.exit(f"unknown protocol: {name}. Known: {list(PROTOCOLS)}")
            if not PROTOCOLS[name].exists():
                sys.exit(f"protocol binary missing: {PROTOCOLS[name]}")
        chosen = list(requested)
    else:
        chosen = [n for n in PROTOCOLS if PROTOCOLS[n].exists()]
        for name in PROTOCOLS:
            if name not in chosen:
                print(f"note: skipping '{name}', not built yet "
                      f"({PROTOCOLS[name]})")
        if not chosen:
            sys.exit("no protocol binaries exist. Build gem5 first.")

    # Two arms pointing at the same binary would silently produce two
    # identical datasets under different labels, which is the worst kind of
    # bug because the numbers look plausible.
    seen = {}
    for name in chosen:
        key = PROTOCOLS[name].resolve()
        if key in seen:
            sys.exit(
                f"'{name}' and '{seen[key]}' are the same binary:\n"
                f"  {key}\n"
                "Running both would label one dataset wrongly. Save the stock "
                "build before editing the protocol:\n"
                "  cp build/X86_MESI_Two_Level/gem5.opt build/gem5-stock.opt")
        seen[key] = name

    return chosen


def main():
    ap = argparse.ArgumentParser(
        description="CSC 5300 gem5 sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=6,
                    help="simulations to run at once (default 6)")
    ap.add_argument("--timeout", type=int, default=5400,
                    help="seconds before a run is abandoned (default 5400)")
    ap.add_argument("--results", default=str(PROJ / "results"),
                    help="where run directories go")
    ap.add_argument("--small", action="store_true",
                    help="use the smaller inputs, for quick checks")
    ap.add_argument("--workload", action="append",
                    help="limit to these workloads (repeatable)")
    ap.add_argument("--threads", action="append", type=int,
                    help="limit to these thread counts (repeatable)")
    ap.add_argument("--topology", action="append",
                    help="limit to these topologies (repeatable)")
    ap.add_argument("--protocol", action="append",
                    help="limit to these protocol arms (repeatable)")
    ap.add_argument("--force", action="store_true",
                    help="redo runs that already have stats.txt")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the matrix and exit")
    args = ap.parse_args()

    workloads = args.workload or list(WORKLOADS)
    threads = args.threads or THREAD_COUNTS
    topologies = args.topology or list(TOPOLOGIES)

    for w in workloads:
        if w not in WORKLOADS:
            sys.exit(f"unknown workload: {w}")
    for t in topologies:
        if t not in TOPOLOGIES:
            sys.exit(f"unknown topology: {t}")

    protocols = resolve_protocols(args.protocol)

    # Check the workload binaries too, before burning a night on a typo.
    for w in workloads:
        if not WORKLOADS[w]["bin"].exists():
            sys.exit(f"workload binary missing: {WORKLOADS[w]['bin']}")

    results_root = Path(args.results)

    jobs = []
    for proto in protocols:
        for w in workloads:
            for t in threads:
                for topo in topologies:
                    name = f"{w}_t{t}_{topo}_{proto}"
                    jobs.append((name, PROTOCOLS[proto], results_root / name,
                                 w, t, topo))

    # Longest-running configurations first, so the slow 16-thread runs are not
    # left straggling alone at the end with five idle cores.
    jobs.sort(key=lambda j: -j[4])

    print(f"{len(jobs)} configurations")
    print(f"  workloads  : {', '.join(workloads)}")
    print(f"  threads    : {', '.join(map(str, threads))}")
    print(f"  topologies : {', '.join(topologies)}")
    print(f"  protocols  : {', '.join(protocols)}")
    print(f"  inputs     : {'small' if args.small else 'full'}")
    print(f"  fabric     : {FABRIC_NODES} nodes, fixed")
    print(f"  results    : {results_root}")
    print()

    if args.dry_run:
        for j in jobs:
            print("  " + j[0])
        return

    results_root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done = 0
    bad = []

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, j, args.timeout, args.force, args.small)
                   for j in jobs]
        for fut in as_completed(futures):
            name, status, secs = fut.result()
            done += 1
            print(f"[{done:3d}/{len(jobs)}] {status:14s} {name}  "
                  f"({secs / 60:.1f} min)", flush=True)
            if status not in ("ok", "skipped"):
                bad.append((name, status))

    print(f"\nfinished in {(time.monotonic() - started) / 60:.1f} minutes")

    if bad:
        print(f"\n{len(bad)} configurations did not produce results:")
        for name, status in bad:
            print(f"  {status:14s} {name}")
        print("\nLook at results/<name>/run.log for each one.")
        sys.exit(1)

    print("every configuration produced stats.txt. Now run parse.py.")


if __name__ == "__main__":
    main()
