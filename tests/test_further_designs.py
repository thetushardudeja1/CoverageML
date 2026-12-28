"""Consistency of the Nyuzi and Ibex data. Each design is loaded in its own process."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECK = """
import numpy as np
from coverageml.data import MEASURES, configurations, line_presence, lines, load, read_runs
for measure in MEASURES:
    table, coverage = read_runs(measure)
    assert len(table) == len(coverage) == {programs} * 18
    assert coverage.shape[1] == len(lines()) == {lines}
    assert table.workload.nunique() == {programs} and len(configurations()) == 18
    assert not table.duplicated(["workload", "configuration"]).any()
    passed = (table.outcome == "PASS").to_numpy()
    assert coverage[passed].any(axis=1).all() and not coverage[~passed].any()
    presence = np.array([line_presence()[c] for c in table.configuration])
    assert not (coverage & ~presence).any()
    _, tests = load(measure)
    assert all(tests.passed[tests.workload == w].any() for w in set(tests.workload))
"""


@pytest.mark.parametrize("design, programs, lines", [("nyuzi", 122, 1155), ("ibex", 181, 1973)])
def test_dataset(design, programs, lines):
    code = CHECK.format(programs=programs, lines=lines)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "COVERAGEML_DESIGN": design}, check=True)
