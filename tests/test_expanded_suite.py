"""Consistency of the additional Nyuzi and Ibex programs with the main data."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECK = """
import numpy as np, pandas as pd
from coverageml.data import DATA, MEASURES, _read, line_presence, read_runs
left_out = pd.read_csv(DATA / "excluded_programs.csv").set_index("program")
assert len(left_out) == {left_out}
for measure in MEASURES:
    main, main_coverage = _read("", measure)
    added, _ = _read("expanded_", measure)
    table, coverage = read_runs(measure)
    assert table.workload.nunique() == {programs} and len(table) == {programs} * 18 == len(coverage)
    assert set(added.workload) == set(left_out.index[left_out.in_expanded_suite == "yes"])
    assert not set(added.workload) & set(main.workload)
    assert not table.duplicated(["workload", "configuration"]).any()
    kept = table.workload.isin(set(main.workload)).to_numpy()
    assert table[kept].reset_index(drop=True).equals(main) and (coverage[kept] == main_coverage).all()
    passed = (table.outcome == "PASS").to_numpy()
    assert not coverage[~passed].any()
    assert not (coverage & ~np.array([line_presence()[c] for c in table.configuration])).any()
    for outcome, column in (("PASS", "passed"), ("FAIL", "failed"), ("LIMIT", "limit_reached")):
        count = (added.outcome == outcome).groupby(added.workload).sum()
        assert (count == left_out.loc[count.index, column]).all()
    usable = added[(added.outcome == "PASS") & (added.runtime_s <= 60)]
    assert usable.workload.value_counts().to_dict() == {usable}
"""


@pytest.mark.parametrize("design, programs, left_out, usable", [
    ("nyuzi", 135, 13, {}), ("ibex", 198, 20, {"ibex_u_mode_exec_test": 8})])
def test_expanded_suite(design, programs, left_out, usable):
    code = CHECK.format(programs=programs, left_out=left_out, usable=usable)
    environment = {**os.environ, "COVERAGEML_DESIGN": design, "COVERAGEML_SUITE": "expanded"}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment, check=True)
