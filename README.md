# CoverageML

Code and data for the paper:

> T. Dudeja and A. N. Tripathi, "Machine Learning-Accelerated RTL Coverage Closure for Open-Source GPU
> Functional Verification," submitted to *IEEE Transactions on Computer-Aided Design of Integrated Circuits
> and Systems* (under review).

CoverageML selects RTL tests for GPU configurations that have not been simulated before. It learns from
the line coverage of earlier configurations, predicts which lines a test will hit and how long it will
run, and simulates the test with the best expected gain next. The repository contains

- the [coverage dataset](#dataset): 49 workloads on 18 configurations of the [Vortex](https://github.com/vortexgpgpu/vortex) RISC-V GPU,
- two further [datasets](#further-designs) for the [Nyuzi](https://github.com/jbush001/NyuziProcessor) GPU and the
  [Ibex](https://github.com/lowRISC/ibex) processor core,
- the method and all baselines,
- one script for each experiment in the paper, and the reference results,
- a check that compares the numbers printed in the paper with these results,
- the scripts for the RTL simulations.

Dataset download: [CoverageML-dataset-1.1.0.zip](https://github.com/thetushardudeja1/CoverageML/releases/download/v1.1.0/CoverageML-dataset-1.1.0.zip)
([release page](https://github.com/thetushardudeja1/CoverageML/releases/tag/v1.1.0)), or browse the files in [`data/`](data).

## Main results

Median improvement over random test selection with default inputs, at 99% of the line coverage reachable on six
configurations that were not used for training (17 evaluation workloads, 100 random splits):

| Coverage | Setting | Fewer tests | Less simulation time |
|---|---|---|---|
| Total | time-aware (α = 0.35) | 3.0× | 19.4× |
| Total | fewest tests (α = 0) | 4.9× | 6.7× |
| Post-reset | time-aware (α = 0.35) | 5.2× | 37.4× |
| Post-reset | fewest tests (α = 0) | 7.5× | 17.1× |

The simulation time does not include the compilation of the configurations. With compilation, the overall time
is 4.1× and 5.2× lower with the default build flow, and 7.1× and 9.4× lower with the faster one (α = 0.35).

The same method with the same parameters on two further designs (total coverage, α = 0.35):

| Design | Programs × configurations | Fewer tests than random | than round-robin | Less simulation time than random | than round-robin |
|---|---|---|---|---|---|
| Nyuzi GPU | 122 × 18 | 5.5× | 4.0× | 57.5× | 42.7× |
| Ibex processor core | 181 × 18 | 8.1× | 7.4× | 7.9× | 6.9× |

On Nyuzi, a few very slow programs dominate the simulation time. In 22 of the 100 splits, total coverage took longer than
60 s, and the speedup over random selection in the summed time of all splits is 13.7×.

## Quick start

The experiments use the recorded simulations, so no RTL simulator is needed. They run on Windows and Linux.

```
conda create -n coverageml --override-channels -c conda-forge --file packages.txt
conda activate coverageml
python -m pytest tests
python experiments/run_all.py --skip-forests
```

The last command takes about 15 minutes on a desktop computer. It writes the results to `output/` and compares them with the
reference results in `results/`. Without `--skip-forests` it also runs the isolation forest baseline,
which takes about five more minutes.

For the further designs, use `python experiments/run_all.py --design nyuzi` or `--design ibex`. The random forest line model in
`ablation.py` needs several gigabytes of memory per process for these designs, so choose a small number of `--jobs`.

A single experiment runs with, for example, `python experiments/closure.py --forests none`.

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) lists the steps for each result, table and figure.
`python experiments/verify_manuscript.py` compares the numbers printed in the paper with the results.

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
| `prediction.py` | `prediction`, `calibration`, `feature_contributions` | Table III, Figs. 3 and 9(a) |
| `fold_divisions.py` | `fold_divisions`, `fold_divisions_summary` | Table III, Section VI-A |
| `closure.py` | `closure`, `closure_improvement`, `closure_splits` | Tables IV and VIII, Fig. 5(a)-(c) |
| `per_configuration.py` | `per_configuration` | Table V |
| `stopping.py` | `stopping` | Table VI |
| `early_stopping.py` | `early_stopping` | Section VI-B |
| `shortest_first.py` | `shortest_first` | Table IV, Section VI-B |
| `guarantee.py` | `guarantee` | Table XI, Section VI-D |
| `influence.py` | `influence`, `influence_summary` | Table VII, Section VI-B |
| `ablation.py` | `ablation`, `model_accuracy`, `reliability` | Table IX, Fig. 6, Section VI-A |
| `sensitivity.py` | `sensitivity` | Table X |
| `sweeps.py` | `sweeps`, `sweeps_by_file` | Table XIII, Fig. 9(b) |
| `worked_example.py` | `worked_example` | Fig. 7 |
| `scaling.py` | `training_configurations`, `suite_size` | Fig. 8 |
| `build_time.py` | `build_time` | Fig. 5(d), Section VI-F |
| `no_training.py` | `no_training` | Table XII, Section VI-G |
| `no_training_sensitivity.py` | `no_training_sensitivity` | Section VI-G |
| `closure.py --forests all --output output/forest_variants` | files in `results/forest_variants` | Section VI-C |
| `expanded_suite.py` with `--design nyuzi` or `ibex` | `expanded_suite`, `expanded_suite_splits` | Section VI-I |
| `closure.py`, `ablation.py`, `early_stopping.py`, `shortest_first.py`, `guarantee.py`, `further_designs.py` with `--design nyuzi` or `ibex` | files in `results/nyuzi` and `results/ibex` | Tables XIV and XV, Fig. 10, Section VI-I |

Values are medians over the splits. `fewer_tests` and `speedup` are medians of the ratios within each split,
relative to random selection with default inputs, and `_p10` and `_p90` are the 10th and 90th percentiles.

### Protocol

Each split takes 12 configurations for training and 6 as unseen. The main experiments use 100
splits with the seeds 9000 to 9099 on the 17 evaluation workloads. The parameters were chosen on the 32
development workloads. The 18 configurations are the same for both groups of workloads. The coverage target
is a share of the lines that all default tests reach on the unseen configurations; it is used for scoring only.

### Information available to the method

The prediction functions accept candidates without results, and
`select` obtains the result of a test only by simulating it. `tests/test_no_leak.py` checks this for Vortex: it replaces
the results of all tests that were not simulated yet and verifies that the selection stays the same.
`tests/test_cross_architecture_no_leak.py` checks all three designs. It changes the coverage, the runtime and the outcome of
these tests separately. It also checks that the training and unseen configurations are disjoint, that the target
does not influence the selection, and that interrupted tests are counted with their time but without coverage.

### Hardware representation

The function `hardware` in `coverageml/data.py` turns a row of `configurations.csv` into the vector **x** of Eq. (1) and the
hardware size *s* of Eq. (5).

| | Vortex | Nyuzi | Ibex |
|---|---|---|---|
| **x**, log₂ of | cores, warps, threads | cores, threads per core, ways and sets of the L1 data and instruction caches, L2 sets, instruction and data TLB entries | breakpoints, PMP regions, 1 + number of performance counters, width of the performance counters |
| **x**, other features | five 0/1 indicators: L2 cache, L3 cache, 4 kB, 64 kB and direct-mapped data cache | none | 14 build options, see below |
| Length of **x** | 8 | 9 | 18 |
| Hardware size *s* | cores × warps × threads | cores × threads per core | 1 |
| Start-up time *t*₀ | 0.300 s | 0.342 s | 0.145 s |

The 14 build options of Ibex are

- `RV32M`, the multiplier: 0 none, 1 slow, 2 fast, 3 single cycle,
- `RV32B`, the bit manipulation extension: 0 none, 1 balanced, 2 full,
- `RV32ZC`, `RegFile` and `BaseIsa`: 0 for `RV32Zca`, `RegFileFF` and `BaseIsaRV32I`, otherwise 1,
- nine switches, 0 or 1: `BranchTargetALU`, `WritebackStage`, `ICache`, `ICacheECC`, `ICacheScramble`, `BranchPredictor`,
  `DbgTriggerEn`, `SecureIbex` and `PMPEnable`.

The number of performance counters can be zero, so its feature is log₂(1 + `MHPMCounterNum`). `RV32E` and `PMPGranularity` are
listed in `configurations.csv` but are not features. The features are not scaled.

All Ibex versions have one thread. With *s* = 1, ln *s* is zero for every test, the slope β in Eq. (5) is estimated as zero,
and Eq. (6) predicts the runtime from the weighted mean and variance of the log runtimes of the same program.

### Parameters

The defaults of `coverageml.Parameters` are the values in the paper. The random forests in
`prediction.py` have 400 trees for Table III and Fig. 3, 300 trees for the calibration runs and 120 trees for the
SHAP values.
The five folds for unseen configurations and unseen workloads are stored in
`experiments/cross_validation_folds.csv`, so that they are the same on every processor.

### Isolation forest

`closure.py` runs the four variants of Table VIII. `closure.py --forests all` runs all 16
variants (predicted coverage or settings as features, refitted or ranked once, four uses of the runtime), and
`closure.py --forests all --workloads development` gives the comparison on the development workloads from which the
reported variant was chosen.

## Dataset

The dataset is in the folder [`data/`](data) of this repository. It can also be downloaded without the code as
[CoverageML-dataset-1.1.0.zip](https://github.com/thetushardudeja1/CoverageML/releases/download/v1.1.0/CoverageML-dataset-1.1.0.zip).

| File in `data/` | Content |
|---|---|
| `runs_total.csv`, `runs_post_reset.csv` | one row per simulation |
| `coverage_total.npz`, `coverage_post_reset.npz` | covered lines, same row order; packed bits, read with `coverageml.data.read_runs` |
| `lines.csv` | source file, line and column of the 999 coverage points, in column order |
| `line_presence.csv` | coverage points that exist in each configuration |
| `configurations.csv` | the 18 configurations with their Vortex build flags |
| `build_times.csv` | compilation time with the default and the faster build flow; four default times were not measured, and `build_time.py` uses the mean of the measured builds for them |
| `kernel_instruction_types.csv` | instruction types in the kernel binaries of ten evaluation workloads |

*Total* coverage counts all activity. *Post-reset* coverage discards the activity before and during the
hardware reset; it comes from separate builds and simulations.

Columns of the run tables:

- `workload_set`: `development` or `evaluation`.
- `workload`: the name in Vortex, with the prefix `ocl_` for OpenCL. `ocl_guassian` is the spelling used by Vortex; the
  paper writes gaussian.
- `input_divisor`: 1 for the default input, 4 or 8 for an input reduced by this factor.
- `outcome`: `PASS`, `FAIL` (wrong result, assertion or crash) or `TIMEOUT` (not finished within the limit;
  the closure experiments use a limit of 60 s, and every run marked `TIMEOUT` took longer).
- `runtime_s`: for a completed run, 0.3 s start-up plus the cycle count times the measured simulation rate of
  the configuration, so it does not depend on the machine load. For other runs, the measured time or the limit.
- `cycles`, `instructions`: performance counters of passing runs. Empty if they were not reported or, for the
  instruction count, not collected (evaluation workloads).

Failed runs contribute no coverage. The total coverage data contain 2,321 simulations. The post-reset data
contain one more, a reduced-input run of `ocl_kmeans`.

### Further designs

`data/nyuzi` and `data/ibex` hold the same kinds of files for the two other designs. `load` reads them if the environment
variable `COVERAGEML_DESIGN` is set to `nyuzi` or `ibex`.

| | Nyuzi | Ibex |
|---|---|---|
| Source version | `55b7220` | `35c95d7` |
| Programs | tests, benchmarks and applications of the Nyuzi repository | RISC-V architecture tests, riscv-tests and their benchmarks, CoreMark, Ibex tests |
| Simulations per coverage measure | 2,196 | 3,258 |
| Coverage points | Verilator lines of `hardware/core` | Verilator lines of `rtl/ibex_*.sv` without the tracer |
| Start-up time *t*₀ | 0.342 s | 0.145 s |

- All programs belong to the evaluation set and use their default input. No parameter was chosen on these designs.
- `runtime_s` is the start-up time plus the measured cycle count divided by the measured simulation rate.
- `LIMIT` in the column `outcome` marks a Nyuzi simulation that was stopped after 300 s of recording. The closure
  experiments use a limit of 60 s, as for Vortex.

#### Excluded programs and the expanded suite

13 Nyuzi and 20 Ibex programs are not in the main evaluation. `excluded_programs.csv` lists each of them with the recorded
outcomes on the 18 configurations and the reason. The list contains programs affected by execution limits, unavailable
testbench functions, or configuration-specific requirements:

- *Execution limits*: none of the 13 Nyuzi programs completes correctly within 60 s on any configuration. `kernel_crash`,
  `libc_memset`, `render_teapot` and `stress_mmu` pass on 1 to 14 configurations, but take longer than 60 s. The other nine
  never pass.
- *Testbench functions*: most of the Ibex programs need interrupts, a debug module, error injection or another input that the
  Ibex simple system does not provide. They pass on no configuration.
- *Configuration-specific requirement*: `ibex_u_mode_exec_test` passes on the 8 Ibex configurations with memory protection and
  reaches the cycle limit on the other 10.
- *Not simulated*: `arch_jalr_01` and `bench_mm` cannot be built (the first is not accepted by the assembler, the second needs
  atomic instructions), and `arch_jal_01` is larger than the memory of the simple system.

Section VI-I evaluates the sensitivity to this choice by restoring all programs that can be built and loaded: all 13 for Nyuzi
(135 programs) and 17 for Ibex (198 programs). `expanded_runs_*.csv` and `expanded_coverage_*.npz` contain the recorded
simulations of the restored programs in the format of the main files. The column `position` is the row of the simulation in the
complete recording. `read_runs` and `load` include them if `COVERAGEML_SUITE` is set to `expanded`.
These files were added after version 1.1.0 and are only in this repository, not in the dataset archive of the release.

| Total coverage, 99%, α = 0.35 | Programs | Fewer tests than random | Less simulation time than random |
|---|---|---|---|
| Nyuzi, main suite | 122 | 5.5× | 57.5× |
| Nyuzi, expanded suite | 135 | 5.9× | 110× |
| Ibex, main suite | 181 | 8.1× | 7.9× |
| Ibex, expanded suite | 198 | 8.7× | 85× |

The simulation time changes much more than the number of tests, because random selection spends it on restored programs that
fail or run into the time limit.

`data/SHA256SUMS` contains the checksums of all data files. `python -m pytest tests/test_checksums.py` verifies them.

## RTL simulations

The scripts in `simulation/` repeat the Vortex simulations on Linux. They need conda, git and curl. The tools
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
not change the RTL. Files are written below `~/vortex-coverage`, or `$SIM_ROOT` if it is set.

### Reproducibility

148 simulations were repeated on a second machine with a different compiler, and 64 simulations of
`c1_w2_t2` after a new installation. All of them gave the same outcomes, cycle counts and covered lines as the first
runs. The compilation options matter for total coverage: with the faster build flow (`SPLIT=1`), the cycle counts and
the post-reset coverage stayed the same in the simulations that were compared, but 9 to 35 coverage points per
simulation changed in total coverage. Verilator initializes registers with random values, and these values differ
during the reset. The dataset was recorded with the default build flow.

## Citation

If you use the code or the dataset, please cite the paper:

```bibtex
@unpublished{dudeja_coverageml,
  author = {Dudeja, Tushar and Tripathi, Abhishek Narayan},
  title  = {Machine Learning-Accelerated {RTL} Coverage Closure for Open-Source {GPU} Functional Verification},
  note   = {Submitted to IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, under review}
}
```

For questions, please open an issue.

## License

The code is licensed under the Apache License 2.0 (`LICENSE`), the dataset and the results under CC BY 4.0
(`LICENSE-DATA`). See `NOTICE` for the parts derived from Vortex.
