"""Loading of the recorded simulations.

A *run* is one simulation of a workload on a configuration with one input size.
A *test* is a pair of workload and configuration. It starts from the smallest
input and moves to the next larger one only if the simulation fails.

The environment variable COVERAGEML_DESIGN selects the design: vortex (default),
nyuzi or ibex. The method and its parameters are the same for all of them.
COVERAGEML_SUITE=expanded adds the Nyuzi or Ibex programs that the main evaluation leaves out.
"""
import os
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DESIGNS = ("vortex", "nyuzi", "ibex")
DESIGN = os.environ.get("COVERAGEML_DESIGN", "vortex")
if DESIGN not in DESIGNS:
    raise ValueError(f"unknown design {DESIGN!r}, use one of {DESIGNS}")
SUITE = os.environ.get("COVERAGEML_SUITE", "main")
if SUITE not in ("main", "expanded") or (SUITE == "expanded" and DESIGN == "vortex"):
    raise ValueError(f"suite {SUITE!r} is not available for {DESIGN}")
DATA = Path(__file__).resolve().parent.parent / "data" / ("" if DESIGN == "vortex" else DESIGN)
TIME_LIMIT = 60.0      # seconds per simulation in the closure experiments
START_UP = {"vortex": 0.3, "nyuzi": 0.342, "ibex": 0.145}[DESIGN]     # constant start-up time t_0 in seconds
INPUT_DIVISORS = (8, 4, 1)
MEASURES = ("total", "post_reset")
CONFIGURATION_FLAGS = ["l2_cache", "l3_cache", "dcache_4k", "dcache_64k", "dcache_1way"]

# options of Ibex; the ordered ones are represented by their level
MULTIPLIER = {"RV32MNone": 0, "RV32MSlow": 1, "RV32MFast": 2, "RV32MSingleCycle": 3}
BIT_MANIPULATION = {"RV32BNone": 0, "RV32BBalanced": 1, "RV32BFull": 2}
SWITCHES = ["BranchTargetALU", "WritebackStage", "ICache", "ICacheECC", "ICacheScramble", "BranchPredictor",
            "DbgTriggerEn", "SecureIbex", "PMPEnable"]


@dataclass(frozen=True)
class Candidates:
    """What is known about tests before they are simulated."""
    workload: np.ndarray
    configuration: np.ndarray
    features: np.ndarray      # vector x of each configuration
    log_size: np.ndarray      # logarithm of the hardware size, see hardware()

    def __len__(self):
        return len(self.workload)


@dataclass(frozen=True)
class Runs(Candidates):
    """Recorded simulations. Time and coverage are only known after a simulation."""
    input_divisor: np.ndarray
    time: np.ndarray          # seconds
    passed: np.ndarray
    coverage: np.ndarray      # runs x lines, all False if the run failed

    def take(self, index):
        return Runs(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def without_results(self):
        """The part of the records that a selection method may see in advance."""
        return Candidates(self.workload, self.configuration, self.features, self.log_size)


@lru_cache(maxsize=None)
def configurations():
    return pd.read_csv(DATA / "configurations.csv").set_index("configuration")


def hardware(names):
    """Features x and logarithm of the hardware size of each named configuration.

    The size is cores * warps * threads for Vortex and cores * threads for Nyuzi. All Ibex cores have one thread.
    """
    table = configurations().loc[names]
    if DESIGN == "nyuzi":
        table = table.astype(float)
        return np.log2(table.to_numpy()), np.log(table.NUM_CORES * table.THREADS_PER_CORE).to_numpy()
    if DESIGN == "ibex":
        features = np.column_stack([
            table.RV32M.map(MULTIPLIER), table.RV32B.map(BIT_MANIPULATION), table.RV32ZC != "RV32Zca",
            table.RegFile != "RegFileFF", table.BaseIsa != "BaseIsaRV32I", table[SWITCHES],
            np.log2(table.DbgHwBreakNum), np.log2(table.PMPNumRegions), np.log2(1 + table.MHPMCounterNum),
            np.log2(table.MHPMCounterWidth)]).astype(float)
        return features, np.zeros(len(table))
    size = table[["cores", "warps", "threads"]].to_numpy()
    features = np.column_stack([np.log2(size), table[CONFIGURATION_FLAGS].to_numpy(float)])
    return features, np.log(size.prod(axis=1).astype(float))


def _read(prefix, measure):
    table = pd.read_csv(DATA / f"{prefix}runs_{measure}.csv", float_precision="round_trip")
    packed = np.load(DATA / f"{prefix}coverage_{measure}.npz")
    return table, np.unpackbits(packed["covered"], axis=1, count=int(packed["shape"][1])).astype(bool)


def read_runs(measure):
    """Return the table of runs and the coverage matrix exactly as recorded."""
    table, coverage = _read("", measure)
    if SUITE == "main":
        return table, coverage
    added, added_coverage = _read("expanded_", measure)
    # the column position is the row of the simulation in the complete recording
    main = np.setdiff1d(np.arange(len(table) + len(added)), added.position)
    order = np.argsort(np.r_[main, added.position])
    table = pd.concat([table, added.drop(columns="position")], ignore_index=True)
    return table.iloc[order].reset_index(drop=True), np.vstack([coverage, added_coverage])[order]


@lru_cache(maxsize=None)
def load(measure, workload_set="evaluation"):
    """Return (runs, tests) for 'evaluation', 'development' or 'all' workloads.

    runs:  one entry per simulation
    tests: one entry per workload and configuration, starting from the smallest input
    """
    table, coverage = read_runs(measure)
    if workload_set != "all":
        keep = (table.workload_set == workload_set).to_numpy()
        table, coverage = table[keep].reset_index(drop=True), coverage[keep]
    passed = ((table.outcome == "PASS") & (table.runtime_s <= TIME_LIMIT)).to_numpy()
    time = np.clip(table.runtime_s.to_numpy(), START_UP, TIME_LIMIT)
    features, log_size = hardware(table.configuration)
    runs = Runs(table.workload.to_numpy(str), table.configuration.to_numpy(str), features, log_size,
                table.input_divisor.to_numpy(), time, passed, coverage & passed[:, None])
    return runs, _combine_inputs(runs)


def _combine_inputs(runs):
    row = {key: i for i, key in enumerate(zip(runs.workload, runs.configuration, runs.input_divisor))}
    pairs = sorted({key[:2] for key in row})
    time, coverage = np.zeros(len(pairs)), np.zeros((len(pairs), runs.coverage.shape[1]), bool)
    for k, pair in enumerate(pairs):
        for divisor in INPUT_DIVISORS:
            i = row.get((*pair, divisor))
            if i is None:
                continue
            time[k] += runs.time[i]          # the time of every attempt counts
            if runs.passed[i]:
                coverage[k] = runs.coverage[i]
                break
            if runs.time[i] >= TIME_LIMIT:   # a larger input would take even longer
                break
    workload, configuration = (np.array(column) for column in zip(*pairs))
    features, log_size = hardware(configuration)
    return Runs(workload, configuration, features, log_size, np.zeros(len(pairs), int), time,
                coverage.any(axis=1), coverage)


@lru_cache(maxsize=None)
def line_presence():
    """Lines that exist in each configuration. Known after compilation, before any simulation."""
    table = pd.read_csv(DATA / "line_presence.csv").set_index("configuration")
    return {name: row.to_numpy(bool) for name, row in table.iterrows()}


def lines():
    return pd.read_csv(DATA / "lines.csv")


def build_times():
    return pd.read_csv(DATA / "build_times.csv")
