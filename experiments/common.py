"""Shared helpers of the experiment scripts. The option --design selects the design before the data are loaded."""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_parser.add_argument("--design")
_design = _parser.parse_known_args()[0].design
if _design:
    os.environ["COVERAGEML_DESIGN"] = _design      # inherited by the worker processes

import numpy as np

from coverageml.data import DESIGN, DESIGNS, MEASURES
from coverageml.evaluation import FIRST_SEED

SPLITS = 100
MAIN = "CoverageML (alpha=0.35)"
RANDOM = "Random, default inputs"


def options(description, splits=SPLITS):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--splits", type=int, default=splits, help="number of random splits")
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                        help="number of worker processes")
    parser.add_argument("--design", choices=DESIGNS, default=DESIGN, help="design whose recorded simulations are used")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / ("" if DESIGN == "vortex" else DESIGN),
                        help="folder of the result files")
    return parser


def run(function, tasks, jobs):
    """Call function(*task) for every task and return the results in the order of the tasks."""
    tasks = list(tasks)
    start = time.time()
    if jobs == 1:
        results = [function(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(function, *zip(*tasks)))
    print(f"{len(tasks)} tasks finished in {time.time() - start:.0f} s")
    return results


def split_tasks(splits, *extra):
    return [(measure, split, *extra) for measure in MEASURES for split in range(splits)]


def save(table, name, folder, digits=4):
    folder.mkdir(parents=True, exist_ok=True)
    table.round(digits).to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
    print(f"\n{name}.csv")
    print(table.round(2).to_string(index=False))


def spread(values, name):
    """Median and 10th/90th percentile."""
    return {name: np.median(values), f"{name}_p10": np.percentile(values, 10),
            f"{name}_p90": np.percentile(values, 90)}


def compare(costs, reference=RANDOM, targets=(0.95, 0.99), methods=None):
    """Summarise {method: tests and seconds per target} over all splits of one measure.

    costs: list with one dictionary per split. The improvements are medians of the
    ratios computed within each split.
    """
    rows = []
    for method in methods or costs[0]:
        cost = np.array([c[method] for c in costs])
        base = np.array([c[reference] for c in costs])
        for i, target in enumerate(targets):
            tests, seconds = cost[:, i, 0], cost[:, i, 1]
            rows.append({"target": target, "method": method, **spread(tests, "tests"), **spread(seconds, "time_s"),
                         **spread(base[:, i, 0] / tests, "fewer_tests"), **spread(base[:, i, 1] / seconds, "speedup"),
                         "faster_in_splits": np.mean(base[:, i, 1] > seconds),
                         "target_missed": int(np.isinf(tests).sum())})
    return rows


def by_measure(tasks, results):
    """Group the results of split_tasks() by coverage measure."""
    return {measure: [r for task, r in zip(tasks, results) if task[0] == measure] for measure in MEASURES}


def random_generator(split):
    """Separate generator for experiments with their own random baseline."""
    return np.random.default_rng(50000 + split)


def seed_of(split):
    return FIRST_SEED + split
