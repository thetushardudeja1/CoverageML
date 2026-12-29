# Reproducing the results

There are two levels of reproduction:

1. **Replaying the recorded simulations.** All results of the paper are calculated from the recorded simulations in `data/`.
   This needs only Python and covers all three designs. The selection methods run in full, and the recorded coverage and
   runtime of a test are revealed when the method selects it.
2. **New RTL simulations.** The scripts in `simulation/` build the simulators and repeat the recording. They exist for
   Vortex only. For Nyuzi and Ibex, the repository contains the recorded data, the configurations and the source versions
   (see the README), but no simulation scripts.

## Installation

```
git clone https://github.com/thetushardudeja1/CoverageML
cd CoverageML
conda create -n coverageml --override-channels -c conda-forge --file packages.txt
conda activate coverageml
```

`packages.txt` fixes the versions with which the reference results were calculated. With other versions of scikit-learn, the
random forests may differ in the last digits.

## Tests

```
python -m pytest tests
```

| File | What is checked |
|---|---|
| `test_no_leak.py`, `test_cross_architecture_no_leak.py` | the selection does not depend on hidden coverage, runtimes, outcomes or the target; training and unseen configurations are disjoint; interrupted tests are counted correctly |
| `test_dataset.py`, `test_further_designs.py`, `test_expanded_suite.py` | size and consistency of the data |
| `test_checksums.py` | SHA-256 checksums of all data files |

To check only that the hidden results of candidates have no influence: `python -m pytest tests -k "leak and hidden"`.

## Main results

| Result | Command |
|---|---|
| Vortex, 19.4× and 37.4× (Table IV) | `python experiments/closure.py --forests none` |
| Nyuzi, 5.5× fewer tests, 57.5× faster (Table XIV) | `python experiments/closure.py --design nyuzi --forests none` |
| Ibex, 8.1× fewer tests, 7.9× faster (Table XIV) | `python experiments/closure.py --design ibex --forests none` |
| Nyuzi with all 135 programs, 5.9× and 110× (Section VI-I) | `python experiments/expanded_suite.py --design nyuzi` |
| Ibex with 198 programs, 8.7× and 85× (Section VI-I) | `python experiments/expanded_suite.py --design ibex` |

The factors are in the columns `fewer_tests` and `speedup` of the row with `target` 0.99 and `method`
`CoverageML (alpha=0.35)` in `closure.csv` or `expanded_suite.csv`. `closure_splits.csv` and `expanded_suite_splits.csv`
contain the tests and time of every split. The speedup is the median of the ratios within each split. It is not the ratio of the
median times.

## All results

```
python experiments/run_all.py                        # Vortex
python experiments/run_all.py --design nyuzi
python experiments/run_all.py --design ibex
python experiments/closure.py --forests all --output output/forest_variants
```

`run_all.py` writes to `output/` and then calls `check_results.py`, which compares every file with the reference in `results/`.
A value is reported as different if it deviates by more than 0.2%. `--jobs N` sets the number of processes. For Nyuzi and Ibex,
the random forest in `ablation.py` needs several gigabytes of memory per process.

## Comparison with the paper

```
python experiments/verify_manuscript.py                       # reference results
python experiments/verify_manuscript.py --output output       # your own results
```

`reference/manuscript_claims.csv` has one row for each number of Tables II to XV and for the main numbers in the text of
Sections III and VI. A row names the result file, the row and the column of the value, or the function that calculates it. The script
reports every printed number that is not the rounded result. For the two statements with
"at least" in Section VI-C, the printed number is the result rounded down. It never writes to the results or to the list.

Not included are numbers that depend on the computer (the prediction time in Section IV-D) and the results of the
repeated RTL simulations in Sections III-B and VI-F, whose recordings are not part of the repository.

## Tables and figures

| Paper | Source |
|---|---|
| Table I | literature, no data |
| Table II | `data/runs_total.csv` |
| Table III | `prediction.py`, `fold_divisions.py` |
| Table IV | `closure.py`, `shortest_first.py` |
| Table V | `per_configuration.py` |
| Table VI | `stopping.py` |
| Table VII | `influence.py` |
| Table VIII | `closure.py` |
| Table IX | `ablation.py` |
| Table X | `sensitivity.py` |
| Table XI | `guarantee.py`, for all three designs |
| Table XII | `no_training.py` |
| Table XIII | `sweeps.py` |
| Table XIV | `closure.py`, for all three designs; `further_designs.py` |
| Table XV | `ablation.py`, for all three designs |
| Fig. 1 | diagram, no data |
| Fig. 2 | `data/runs_total.csv`, `data/coverage_*.npz` |
| Fig. 3 | `prediction.py` |
| Fig. 4 | coverage of the tests in the order in which `closure.py` selects them |
| Fig. 5 | (a)–(c) `closure.py`, (d) `build_time.py` |
| Fig. 6 | `ablation.py` |
| Fig. 7 | `worked_example.py` |
| Fig. 8 | `scaling.py` |
| Fig. 9 | (a) `prediction.py`, (b) `sweeps.py` |
| Fig. 10 | as Fig. 4, with `--design nyuzi` and `--design ibex`; values at 5 to 120 s in `budgets.csv` from `further_designs.py` |

The repository contains the data behind the figures but not the scripts that draw them. The points of the scatter plots in
Fig. 3 and the complete curves in Figs. 4 and 10 are not stored as files. The curves reach the 95% and 99% targets at the values in `closure.csv`.

## New RTL simulations of Vortex

See the section *RTL simulations* of the README. The scripts need Linux and a machine with many cores for the complete set.
`collect.py` writes the new recordings in the format of `data/`, so all experiments can be repeated with them. The simulation time
in the tables is calculated from the cycle count and the measured simulation rate. It does not depend on the load of the machine, but
new rates are measured if the simulations run on another computer.
