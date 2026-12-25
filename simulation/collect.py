"""Turn the simulation folders into the files of the dataset.

usage: python collect.py RUNS OUTPUT

RUNS is the folder with <measure>/<configuration>/<workload>/d<divisor>/. It writes
runs_<measure>.csv, coverage_<measure>.npz, lines.csv and line_presence.csv to OUTPUT.
"""
import csv
import gzip
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

MEASURES = ("total", "post_reset")
START_UP = 0.3                      # seconds
FAILURE = re.compile(r"FAILED|[Mm]ismatch|Error: |error: ")
WORKLOADS = {row["workload"]: row for row in csv.DictReader(open(Path(__file__).with_name("workloads.csv")))}


def read_coverage(path):
    """Return {(file, line, column): hit count}. Module instances are merged."""
    counts = {}
    with gzip.open(path, "rt", encoding="latin1") as file:
        for text in file:
            if not text.startswith("C '"):
                continue
            key, count = text[3:].rsplit("' ", 1)
            field = dict(item.split("\x02", 1) for item in key.split("\x01") if "\x02" in item)
            point = os.path.basename(field.get("f", "")), int(field.get("l", 0)), field.get("n", "")
            counts[point] = counts.get(point, 0) + int(count)
    return counts


def read_run(folder):
    measure, configuration, workload, divisor = folder.parts[-4:]
    run = dict(measure=measure, configuration=configuration, workload=workload, input_divisor=int(divisor[1:]),
               outcome="TIMEOUT", seconds=np.nan, cycles=0, instructions=0, present=frozenset(), hit=frozenset())
    if not (folder / "status.csv").exists():
        return run
    fields = (folder / "status.csv").read_text().strip().split(",")
    outcome, seconds, cycles = fields[-4], float(fields[-2]), int(fields[-1] or 0)
    log = (folder / "run.log").read_text(errors="replace") if (folder / "run.log").exists() else ""
    if outcome == "PASS" and (FAILURE.search(log) or cycles >= 2 ** 32):
        outcome, cycles = "FAIL", 0     # wrong results although the exit code is 0
    run.update(outcome=outcome, seconds=seconds)
    if (folder / "coverage.dat.gz").exists():
        counts = read_coverage(folder / "coverage.dat.gz")
        run["present"] = frozenset(counts)
        if outcome == "PASS":
            run["hit"] = frozenset(point for point, count in counts.items() if count)
    if outcome != "TIMEOUT" and cycles < 2 ** 32:       # larger values come from runs that were aborted at the start
        run["cycles"] = cycles
    if outcome == "PASS":
        performance = re.findall(r"PERF: instrs=(\d+)", log)
        run["instructions"] = int(performance[-1]) if performance else 0
    return run


def seconds_per_cycle(runs):
    """Median simulation rate of one configuration, from long runs if there are enough of them."""
    for minimum in (5, 2, 0.5, 0):
        rates = [r["seconds"] / r["cycles"] for r in runs
                 if r["outcome"] == "PASS" and r["cycles"] and r["seconds"] >= minimum]
        if len(rates) >= 3:
            break
    return np.median(rates) if rates else np.nan


def main(source, output):
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(read_run, sorted(p for p in source.glob("*/*/*/d*") if p.is_dir()), chunksize=8))
    if not runs:
        sys.exit(f"no simulations found in {source}")
    points = sorted(set().union(*(r["present"] for r in runs)), key=lambda p: "|".join(map(str, p)))
    index = {point: i for i, point in enumerate(points)}
    pd.DataFrame(points, columns=["file", "line", "column"]).to_csv(output / "lines.csv", index=False, lineterminator="\n")

    configurations = sorted({r["configuration"] for r in runs})
    presence = np.zeros((len(configurations), len(points)), int)
    for i, name in enumerate(configurations):
        for point in set().union(*(r["present"] for r in runs if r["configuration"] == name)):
            presence[i, index[point]] = 1
    pd.DataFrame(presence, configurations, [f"L{i}" for i in range(len(points))]).rename_axis("configuration").to_csv(
        output / "line_presence.csv", lineterminator="\n")

    for measure in MEASURES:
        part = [r for r in runs if r["measure"] == measure]
        if not part:
            continue
        development = [r for r in part if WORKLOADS[r["workload"]]["set"] == "development" and r["workload"][:4] != "ocl_"]
        rate = {c: seconds_per_cycle([r for r in development if r["configuration"] == c]) for c in configurations}
        table, covered = [], np.zeros((len(part), len(points)), bool)
        for i, r in enumerate(part):
            covered[i, [index[point] for point in r["hit"]]] = True
            # the runtime of a simulation follows from its cycles, so it does not depend on the machine load
            time = START_UP + r["cycles"] * rate[r["configuration"]] if r["cycles"] else r["seconds"]
            info = WORKLOADS[r["workload"]]
            table.append({"workload_set": info["set"], "workload": r["workload"], "type": info["type"],
                          "configuration": r["configuration"], "input_divisor": r["input_divisor"],
                          "outcome": r["outcome"], "runtime_s": 1800.0 if np.isnan(time) else time,
                          "cycles": r["cycles"] if r["outcome"] == "PASS" and r["cycles"] else "",
                          "instructions": r["instructions"] or ""})
        pd.DataFrame(table).to_csv(output / f"runs_{measure}.csv", index=False, lineterminator="\n")
        np.savez_compressed(output / f"coverage_{measure}.npz", covered=np.packbits(covered, axis=1),
                            shape=np.array(covered.shape))
        print(f"{measure}: {len(part)} simulations, {len(points)} lines, {covered.any(axis=0).sum()} reached")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
