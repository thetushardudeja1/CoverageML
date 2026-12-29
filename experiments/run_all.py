"""Run all experiments and compare the results with the reference results of the paper.

usage: python experiments/run_all.py [--design vortex|nyuzi|ibex] [--jobs N] [--skip-forests]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = ("prediction", "fold_divisions", "per_configuration", "stopping", "sensitivity", "scaling", "build_time",
               "no_training", "no_training_sensitivity", "early_stopping", "shortest_first", "guarantee", "influence",
               "sweeps", "worked_example", "ablation", "closure")
FURTHER_DESIGNS = ("further_designs", "early_stopping", "shortest_first", "guarantee", "expanded_suite", "ablation",
                   "closure")       # nyuzi and ibex

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", choices=("vortex", "nyuzi", "ibex"), default="vortex")
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--skip-forests", action="store_true", help="leave out the slow isolation forest baseline")
    args = parser.parse_args()
    for name in EXPERIMENTS if args.design == "vortex" else FURTHER_DESIGNS:
        print(f"\n=== {name}", flush=True)
        start = time.time()
        command = [sys.executable, str(HERE / f"{name}.py"), "--design", args.design, "--jobs", str(args.jobs)]
        if name == "closure" and args.skip_forests:
            command += ["--forests", "none"]
        subprocess.run(command, check=True)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
    sys.exit(subprocess.run([sys.executable, str(HERE / "check_results.py"), "--design", args.design]).returncode)
