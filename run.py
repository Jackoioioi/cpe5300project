#!/usr/bin/env python3
## run.py - script to sweep every configuration
##
## 4 inputs: workload x thread count x topology x protocol.
##
## constants
##   * The simulated fabric is ALWAYS 16 nodes, 16 L2 banks and 16 directories,
##     no matter how many threads the workload uses. Only the thread count
##     varies. If the network shrank with the thread count you would be moving
##     two variables at once and could not attribute any result to either.
##
##   * TimingSimpleCPU, not O3. O3 is far slower and 80 runs would not finish.
##     An in-order core also exposes every cycle of coherence latency, which
##     makes attribution clean, at the cost of making any improvement an
##     optimistic bound. Say so in the paper.
##
##   * --access-backing-store is needed since Ruby otherwise cannot service the
##     functional memory reads that syscall emulation performs.
##
##	Splash-3 gets -l6, telling it the cache line is 64 bytes. Its default of
##	16 would make it pad data for the wrong line size and distort exactly the
##	sharing behaviour this project measures.
##
## Usage:
##     source ~/csc5300/project/env.sh
##     python3 run.py --dry-run                 // print the matrix, run nothing
##     python3 run.py --jobs 6                  // run the whole sweep
##     python3 run.py --jobs 6 --protocol stock // just one protocol arm
##     python3 run.py --workload locktest --threads 4   // one slice, for testing
##
## finished runs are skipped on re-invocation, so an interrupted sweep resumes
## where it left off. Pass --force to redo them.
##

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

## --------------------------------------------------------------------------
## Paths. These come from env.sh; override on the command line if you need to.
## --------------------------------------------------------------------------
GEM5_ROOT = Path(os.environ.get("GEM5_ROOT", Path.home() / "csc5300/gem5"))
GEM5_SE = Path(os.environ.get("GEM5_SE", GEM5_ROOT / "configs/deprecated/example/se.py"))
SPLASH = Path(os.environ.get("SPLASH_ROOT", Path.home() / "csc5300/Splash-3"))
PROJ = Path(os.environ.get("PROJ_ROOT", Path.home() / "csc5300/project"))

## --------------------------------------------------------------------------
## The fixed machine. Everything here is held constant across every run.
## --------------------------------------------------------------------------
FABRIC_NODES = 16          ## cores, L2 banks and directories, always
MEM_SIZE = "1GB"
CPU_TYPE = "TimingSimpleCPU"
MESH_ROWS = 4              ## 4x4 = 16 routers

## --------------------------------------------------------------------------
## Protocol arms. Each is a gem5 binary, since the coherence protocol is
## chosen at BUILD time, not run time.
##
## TODO: add the modified build once it exists, e.g.
##     "migratory": GEM5_ROOT / "build/X86_MESI_Migratory/gem5.opt",
## --------------------------------------------------------------------------
PROTOCOLS = {
    "stock": Path(os.environ.get(
        "GEM5_BIN", GEM5_ROOT / "build/X86_MESI_Two_Level/gem5.opt")),
    ## do same for modified protocol
}

## --------------------------------------------------------------------------
## Workloads. The input sizes below are STARTING POINTS, not final values.
## Calibrate them: every run should finish in under about 15 minutes at 16
## threads, or the sweep will not fit in a night. Shrink anything slower and
## record the final sizes in the paper.
##
## Constraints worth knowing before you change these:
##   FFT    2^m points; sqrt(2^m) must be >= thread count
##   LU     matrix size divisible by the block size
##   RADIX  key count divisible by the thread count
##   OCEAN  grid must be a power of two plus two (130, 258, 514, ...)
##   all Splash-3 kernels want a power-of-two thread count
## --------------------------------------------------------------------------
WORKLOADS = {
    "locktest": {
        "bin": PROJ / "microbench/locktest",
        "args": lambda p: f"{p} 20000",
    },
    "fft": {
        "bin": SPLASH / "codes/kernels/fft/FFT",
        "args": lambda p: f"-m16 -p{p} -l6",
    },
    "lu": {
        "bin": SPLASH / "codes/kernels/lu/contiguous_blocks/LU",
        "args": lambda p: f"-n256 -p{p} -b16",
    },
    ## TODO: radix and ocean still to wire in
    ##   radix: SPLASH / codes/kernels/radix/RADIX
    ##          args  -p{p} -n262144 -r1024
    ##   ocean: SPLASH / codes/apps/ocean/contiguous_partitions/OCEAN
    ##          args  -n130 -p{p}
}

THREAD_COUNTS = [1, 4, 8, 16]

TOPOLOGIES = {
    "crossbar": ["--topology=Crossbar"],
    "mesh": ["--topology=Mesh_XY", f"--mesh-rows={MESH_ROWS}"],
}


def build_command(binary, outdir, workload, threads, topology):
    ## Assemble one gem5 invocation.
    spec = WORKLOADS[workload]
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
        ## The = form matters: Splash-3 arguments start with a dash, and
        ## argparse would otherwise read them as gem5's own flags.
        f"--options={spec['args'](threads)}",
    ]


def run_one(job, timeout, force):
    ## Run a single configuration. Returns (name, status, seconds).
    name, binary, outdir, workload, threads, topology = job
    stats = outdir / "stats.txt"

    ##if status file already exists then it was already run so skip
    ##might change this 
    if stats.exists() and stats.stat().st_size > 0 and not force:
        return (name, "skipped", 0.0)

    ##making subdirectory and building the command for gem5 to run
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(binary, outdir, workload, threads, topology)
    start = time.monotonic() ##start time for testing

    with (outdir / "run.log").open("w") as log:
        result = subprocess.run(
            cmd,
            cwd=GEM5_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT, ##outputs error returncode on return
            timeout=timeout,
        )

    end = time.monotonic() - start

    if result.returncode != 0:
        return (name, "failed", end)

    return (name, "passed", end)


def parse_args():
    ap = argparse.ArgumentParser(description="CSC 5300 gem5 sweep",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=6,
                    help="simulations to run at once (default 6; you have 6 cores)")
    ap.add_argument("--timeout", type=int, default=5400,
                    help="seconds before a run is abandoned (default 5400)")
    ap.add_argument("--results", default=str(PROJ / "results"),
                    help="where run directories go")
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
    return ap.parse_args()


def main():
    args = parse_args()

    workloads = args.workload or list(WORKLOADS)
    threads = args.threads or THREAD_COUNTS
    topologies = args.topology or list(TOPOLOGIES)
    protocols = args.protocol or list(PROTOCOLS)

    for w in workloads:
        if w not in WORKLOADS:
            sys.exit(f"unknown workload: {w}")
    for t in topologies:
        if t not in TOPOLOGIES:
            sys.exit(f"unknown topology: {t}")
    for p in protocols:
        if p not in PROTOCOLS:
            sys.exit(f"unknown protocol: {p}. Known: {list(PROTOCOLS)}")

    results_root = Path(args.results)

    ## Sanity-check the binaries before burning a night on a typo. ??????wtf does this mean
    for p in protocols:
        if not PROTOCOLS[p].exists():
            sys.exit(f"protocol binary missing: {PROTOCOLS[p]}")
    for w in workloads:
        if not WORKLOADS[w]["bin"].exists():
            sys.exit(f"workload binary missing: {WORKLOADS[w]['bin']}")

    jobs = []
    for p in protocols:
        for w in workloads:
            for t in threads:
                for topo in topologies:
                    name = f"{w}_t{t}_{topo}_{p}"
                    jobs.append((name, PROTOCOLS[p], results_root / name,
                                 w, t, topo))

    ## Longest-running configurations first, so the slow 16-thread runs are
    ## not left straggling alone at the end with five idle cores.
    jobs.sort(key=lambda j: -j[4])

    print(f"{len(jobs)} configurations")
    print(f"  workloads  : {', '.join(workloads)}")
    print(f"  threads    : {', '.join(map(str, threads))}")
    print(f"  topologies : {', '.join(topologies)}")
    print(f"  protocols  : {', '.join(protocols)}")
    print(f"  fabric     : {FABRIC_NODES} nodes, fixed")
    print(f"  results    : {results_root}")
    print()

    if args.dry_run:
        for j in jobs:
            print("  " + j[0])
        return

    results_root.mkdir(parents=True, exist_ok=True)

    ## TODO: pseudocode for the actual sweep
    ##   started = now, done = 0, bad = []
    ##   with a ThreadPoolExecutor(max_workers=args.jobs):
    ##       submit run_one(job, args.timeout, args.force) for every job
    ##       as each future completes:
    ##           done += 1
    ##           print "[done/total] status name (minutes)", flush stdout
    ##           if status is not "ok" or "skipped", add to bad
    ##   print total wall time in minutes
    ##   if bad is non-empty:
    ##       list each failed config with its status
    ##       point the user at results/<name>/run.log
    ##       exit with code 1
    ##   otherwise print "every configuration produced stats.txt. Now run parse.py."

    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        running = []
        for job in jobs:
            cur_run = executor.submit(
                run_one, 
                job,
                args.timeout,
                args.force,
            )
            running.append(cur_run)

        for run in as_completed(running): ##returns whichever tasks completed first, in that order
            name, status, seconds = run.result()

            print(f"{name}: {status} in {seconds / 60:.1f} min\n", flush=True,) ##want to flush output immediately to see in logs 

    end = time.monotonic() - start
    print(f"Finished in {end / 60:.1f} minutes\n")

if __name__ == "__main__":
    main()
