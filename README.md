# CoverageML

Code and data for the paper *Machine Learning-Accelerated RTL Coverage Closure for Open-Source GPU
Functional Verification*.

CoverageML selects RTL tests for GPU configurations that have not been simulated before. It learns from
the line coverage of earlier configurations, predicts which lines a test will hit and how long it will
run, and simulates the test with the best expected gain next. The repository contains

- the coverage dataset: 49 workloads on 18 configurations of the [Vortex](https://github.com/vortexgpgpu/vortex) RISC-V GPU,
- the method and all baselines,
- one script for each experiment in the paper, and the reference results,
- the scripts for the RTL simulations.

## Quick start

The experiments use the recorded simulations, so no RTL simulator is needed. They run on Windows and Linux.

```
conda create -n coverageml --override-channels -c conda-forge --file packages.txt
conda activate coverageml
python -m pytest tests
python experiments/run_all.py --skip-forests
```

The last command takes about ten minutes on a desktop computer. It writes the results to `output/` and compares them with the
reference results in `results/`. Without `--skip-forests` it also runs the isolation forest baseline,
which takes about five more minutes.

A single experiment runs with, for example, `python experiments/closure.py --forests none`.

## Using the method

```python
from coverageml import Parameters, RecordedSimulator, predict_line_hits, predict_runtime, select
from coverageml.data import line_presence, load

runs, tests = load("total")                                 # or "post_reset"
unseen = tests.configuration == "c4_w4_t4"
training, candidates = tests.take(~unseen), tests.take(unseen)

known = candidates.without_results()                        # no coverage, no runtime
probability = predict_line_hits(known, training, line_presence())
runtime = predict_runtime(known, training)

for step in select(probability, runtime, RecordedSimulator(candidates), Parameters(alpha=0.35), minimum_gain=1):
    print(candidates.workload[step.test], step.finished, round(step.clock, 1), "s")
```

To use a live simulator, replace `RecordedSimulator` by an object with a method
`run(test, limit)` that returns `(finished, coverage, seconds)`.

## Experiments

| Script in `experiments/` | Result files | Paper |
|---|---|---|
| `prediction.py` | `prediction`, `calibration`, `feature_contributions` | Table III, Figs. 4 and 9(a) |
| `closure.py` | `closure`, `closure_improvement`, `closure_splits` | Tables IV and VII, Fig. 5 |
| `per_configuration.py` | `per_configuration` | Table V |
| `stopping.py` | `stopping` | Table VI |
| `ablation.py` | `ablation`, `model_accuracy`, `reliability` | Table VIII, Fig. 6 |
| `sensitivity.py` | `sensitivity` | Table IX |
| `sweeps.py` | `sweeps`, `sweeps_by_file` | Table X, Fig. 9(b) |
| `worked_example.py` | `worked_example` | Fig. 7 |
| `scaling.py` | `training_configurations`, `suite_size` | Fig. 8 |
| `build_time.py` | `build_time` | compilation time |
| `no_training.py` | `no_training` | selection without training coverage |

Values are medians over the splits. `fewer_tests` and `speedup` are medians of the ratios within each split,
relative to random selection with default inputs, and `_p10` and `_p90` are the 10th and 90th percentiles.

**Protocol.** Each split takes 12 configurations for training and 6 as unseen. The main experiments use 100
splits with the seeds 9000 to 9099 on the 17 evaluation workloads. The parameters were chosen on the 32
development workloads. The 18 configurations are the same for both groups of workloads. The coverage target
is a share of the lines that all default tests reach on the unseen configurations; it is used for scoring only.

**Information available to the method.** The prediction functions accept candidates without results, and
`select` obtains the result of a test only by simulating it. `tests/test_no_leak.py` checks this: it replaces
the results of all tests that were not simulated yet and verifies that the selection stays the same.

**Parameters.** The defaults of `coverageml.Parameters` are the values in the paper.

## Dataset

| File in `data/` | Content |
|---|---|
| `runs_total.csv`, `runs_post_reset.csv` | one row per simulation |
| `coverage_total.npz`, `coverage_post_reset.npz` | covered lines, same row order; packed bits, read with `coverageml.data.read_runs` |
| `lines.csv` | source file, line and column of the 999 coverage points, in column order |
| `line_presence.csv` | coverage points that exist in each configuration |
| `configurations.csv` | the 18 configurations with their Vortex build flags |
| `build_times.csv` | compilation time with the default and the faster build flow |
| `kernel_instruction_types.csv` | instruction types in the kernel binaries of ten evaluation workloads |

*Total* coverage counts all activity. *Post-reset* coverage discards the activity before and during the
hardware reset; it comes from separate builds and simulations.

Columns of the run tables:

- `workload_set`: `development` or `evaluation`.
- `input_divisor`: 1 for the default input, 4 or 8 for an input reduced by this factor.
- `outcome`: `PASS`, `FAIL` (wrong result, assertion or crash) or `TIMEOUT` (not finished within the limit;
  the closure experiments use a limit of 60 s, and every run marked `TIMEOUT` took longer).
- `runtime_s`: for a completed run, 0.3 s start-up plus the cycle count times the measured simulation rate of
  the configuration, so it does not depend on the machine load. For other runs, the measured time or the limit.
- `cycles`, `instructions`: performance counters of passing runs. Empty if they were not reported or, for the
  instruction count, not collected (evaluation workloads).

Failed runs contribute no coverage. The total coverage data contain 2,321 simulations. The post-reset data
contain one more, a reduced-input run of `ocl_kmeans`.

## RTL simulations

The scripts in `simulation/` repeat the simulations on Linux. They need conda, git and curl. The tools
and the Vortex source take about 3 GB and each of the 36 builds about 200 MB. The complete set needs a machine
with many cores.

```
cd simulation
./setup.sh                                # tools and the patched Vortex source
./setup_opencl.sh                         # only for the OpenCL workloads
./build.sh total c1_w2_t2                 # one simulator
./run.sh total c1_w2_t2 vecadd 8          # one simulation with the input reduced by 8
./run_all.sh                              # everything
python collect.py ~/vortex-coverage/runs new_data
```

Every configuration is compiled in its own folder, and every simulation writes a new coverage file.
`vortex_coverage.patch` adds line coverage and the post-reset option to the Vortex simulation driver; it does
not change the RTL. After a new installation, 64 repeated simulations of `c1_w2_t2` gave the same outcomes, cycle
counts and covered lines as the dataset. Files are written below `~/vortex-coverage`, or `$SIM_ROOT` if it is set. Line coverage
that includes the reset can differ by a few lines between two builds, because Verilator initializes registers
with random values.

## License

The code is licensed under the Apache License 2.0 (`LICENSE`), the dataset and the results under CC BY 4.0
(`LICENSE-DATA`). See `NOTICE` for the parts derived from Vortex.
