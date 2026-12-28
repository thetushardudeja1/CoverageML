"""Run all experiments and compare the results with the reference results of the paper.

usage: python experiments/run_all.py [--jobs N] [--skip-forests]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = ("prediction", "per_configuration", "stopping", "sensitivity", "scaling", "build_time", "no_training",
               "no_training_sensitivity", "early_stopping", "sweeps", "worked_example", "ablation", "closure")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--skip-forests", action="store_true", help="leave out the slow isolation forest baseline")
    args = parser.parse_args()
    for name in EXPERIMENTS:
        print(f"\n=== {name}", flush=True)
        start = time.time()
        command = [sys.executable, str(HERE / f"{name}.py"), "--jobs", str(args.jobs)]
        if name == "closure" and args.skip_forests:
            command += ["--forests", "none"]
        subprocess.run(command, check=True)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
    sys.exit(subprocess.run([sys.executable, str(HERE / "check_results.py")]).returncode)
