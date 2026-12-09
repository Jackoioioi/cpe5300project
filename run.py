#!/usr/bin/env python3
# overall architecture is x86 ARM ISA using w/Ruby memory one L2 each core w/16 cores
# 4 inputs to run script: workload, thread count, topology, and protocol
# using 16 nodes, 16 L2 banks and 16 directories, but changing thread counts from 1-16
# using in-order model w/TimingSimpleCPU
#
# Usage:
#     source ~/csc5300/project/env.sh
#     python3 run.py --dry-run                 //prints an empty matrix, doesn't run yet
#     python3 run.py --jobs 6                  //runs the whole sweep
#     python3 run.py --jobs 6 --protocol stock //runs one coherence protocol
#     python3 run.py --workload locktest --threads 4   //runs one workload/individual test
#
# if run marked as finished, when rerun the sweep it won't run again and just runs the incompleted ones
# but can use --force if want to redo completed runs, in case of errors

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

#paths from env.sh for running suprocesses
GEM5_ROOT = Path(os.environ.get("GEM5_ROOT", Path.home() / "csc5300/gem5"))
GEM5_SE = Path(os.environ.get("GEM5_SE", GEM5_ROOT / "configs/deprecated/example/se.py"))
SPLASH = Path(os.environ.get("SPLASH_ROOT", Path.home() / "csc5300/Splash-3"))
PROJ = Path(os.environ.get("PROJ_ROOT", Path.home() / "csc5300/project"))

#params for gem5 machine
FABRIC_NODES = 16
MEM_SIZE = "1GB"
CPU_TYPE = "TimingSimpleCPU"
MESH_ROWS = 4   #4x4 = 16 routers

#cache coherence protocols to pick from, standard mesi, and modified migratory protocol
#stock is copy of the unmodified mesi build:
#   cp build/X86_MESI_Two_Level/gem5.opt build/gem5-stock.opt
#migratory is our modified protocol
PROTOCOLS = {
    "stock": Path(os.environ.get(
        "GEM5_BIN", GEM5_ROOT / "build/X86_MESI_Two_Level/gem5.opt")),
        "migratory": GEM5_ROOT / "build/X86_MESI_Migratory/gem5.opt",
}

#param details:
#  FFT: 2^m points, sqrt(2^m) must be >= thread count
#  LU: matrix size divisible by block size
#  RADIX: key count divisible by thread count
#  OCEAN: grid must be (n^2) + 2 (ex: instead of 128, 130)
#  Splash-3 kernels: power of 2 thread count

WORKLOADS = {
    "locktest": {
        "bin": PROJ / "microbench/locktest",
        "args": lambda p: f"{p} {320000 // p}",
        "args_small": lambda p: f"{p} {320000 // p}",
    },
    "migrationtest": {
        "bin": PROJ / "microbench/migrationtest",
        "args": lambda p: "100000",
        "args_small": lambda p: "10000",
    },
    "fft": {
        "bin": SPLASH / "codes/kernels/fft/FFT",
        "args": lambda p: f"-m18 -p{p} -l6", #-l6 means log2 ^6 so we want 64 byte cache line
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

#assembling the workload, small for running smaller data set (smaller params)
def build_command(binary, outdir, workload, threads, topology, small):
    spec = WORKLOADS[workload]
    if small:
        args = spec["args_small"](threads)
    else:
        args = spec["args"](threads)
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
        "-c", str(spec["bin"]), #apparently splah-3 args use -
        f"--options={spec['args'](threads)}",
    ]

#run a gem5 configuration, returns name, status, and run time results
def run_one(job, timeout, force, small):
    name, binary, outdir, workload, threads, topology = job
    stats = outdir / "stats.txt"

    #if previoius run good and not forcing to rerun all then we can skip
    if stats.exists() and stats.stat().st_size > 0 and not force:
        return (name, "skipped", 0.0)

    outdir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(binary, outdir, workload, threads, topology, small)

    start = time.monotonic()
    try: #writing results to log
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

#check if the requested protocol binaries exist and return
def check_protocols(requested):
    if requested: #protocol param not required to run, defaults to stock
        for name in requested:
            if name not in PROTOCOLS:
                sys.exit(f"unknown protocol: {name}. Known: {list(PROTOCOLS)}")
            if not PROTOCOLS[name].exists(): ##checking if the path exists
                sys.exit(f"protocol binary missing: {PROTOCOLS[name]}")
        chosen = list(requested)
    else:
        chosen = []
        for prot in PROTOCOLS:
            if PROTOCOLS[prot].exists():
                chosen.append(prot)
        for name in PROTOCOLS:
            if name not in chosen:
                print(f"note: skipping '{name}', not built yet "
                      f"({PROTOCOLS[name]})")
        if not chosen:
            sys.exit("no protocol binaries exist. Build gem5 first.")

    #mesi and modified migratory can't point to same binary or can mess up results and labeling
    seen = {}
    for name in chosen:
        path = PROTOCOLS[name].resolve()
        if path in seen:
            sys.exit(
                f"'{name}' and '{seen[path]}' are the same binary:\n"
                f"  {path}\n"
                "save the stock binary before rebuilding modified protocol:\n"
                "  cp build/X86_MESI_Two_Level/gem5.opt build/gem5-stock.opt")
        seen[path] = name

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

    #checking if invalid workload/topology inputs
    for w in workloads:
        if w not in WORKLOADS:
            sys.exit(f"unknown workload: {w}")
    for t in topologies:
        if t not in TOPOLOGIES:
            sys.exit(f"unknown topology: {t}")

    #check if protocol params were given for run, and if paths exist
    protocols = check_protocols(args.protocol)

    #make sure all workloads exist
    for w in workloads:
        if not WORKLOADS[w]["bin"].exists():
            sys.exit(f"workload binary missing: {WORKLOADS[w]['bin']}")

    results_root = Path(args.results)

    #one job for every combination of workload, thread count, topology, protocol
    jobs = []
    for proto in protocols:
        for w in workloads:
            for t in threads:
                for topo in topologies:
                    name = f"{w}_t{t}_{topo}_{proto}"
                    jobs.append((name, PROTOCOLS[proto], results_root / name,
                                 w, t, topo))

    #start the biggest thread count run first so finishes early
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
    bad = [] #for any runs that have bad status, for printing later

    #running jobs with threadpool to run concurrently
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        running = []
        for job in jobs: #submitting jobs to threadpool scheduler, and adding to running list
            cur_run = pool.submit(run_one, job, args.timeout, args.force, args.small)
            running.append(cur_run)

        for run in as_completed(running): #returns whichever completes first
            name, status, secs = run.result()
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
