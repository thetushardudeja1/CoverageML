"""Compare the numbers printed in the paper with the results.

usage: python experiments/verify_manuscript.py [--output output] [--report report.csv]

reference/manuscript_claims.csv has one row for each printed number. The column source is a result file, and rows and
column select one value in it. A source that starts with "computed:" is a function of this file, which calculates the value
from the split results or from the dataset. A number agrees if the value rounds to the printed one. For the
statements marked "at least" in the column comparison, the printed number is the value rounded down. The printed numbers
are only compared, never used in a calculation. Without --output, the reference results in results/ are checked.
"""
import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
MAIN, RANDOM, ORACLE = "CoverageML (alpha=0.35)", "Random, default inputs", "Time oracle"
MEASURES = ("total", "post_reset")
STORED_DIGITS = 6e-5            # the result files keep four decimals


@lru_cache(None)
def table(path):
    return pd.read_csv(path)


def look_up(folder, source, rows, column):
    """One value of a result file. rows is a list of conditions such as 'coverage=total; target=0.99'."""
    result = table(folder / source)
    for condition in filter(None, rows.split("; ")):
        name, value = condition.split("=", 1)
        numeric = pd.api.types.is_numeric_dtype(result[name])
        result = result[np.isclose(result[name], float(value)) if numeric else result[name].astype(str) == value]
    if len(result) != 1:
        raise LookupError(f"{len(result)} rows of {source} match {rows!r}")
    return float(result[column].iloc[0])


# ---- values from the individual splits ----

def split_costs(folder, measure, method, column, target=0.99, source="closure_splits.csv"):
    result = table(folder / source)
    result = result[(result.coverage == measure) & (result.method == method) & (result.target == target)]
    return result.sort_values("split")[column].to_numpy()


def summed_speedup(folder, measure, design):
    return (split_costs(folder / design, measure, RANDOM, "time_s").sum()
            / split_costs(folder / design, measure, MAIN, "time_s").sum())


def summed_speedup_shortest(folder, measure, design):
    rows = f"coverage={measure}; target=0.99; method="
    return (look_up(folder / design, "shortest_first.csv", rows + "Shortest predicted runtime first", "time_all_splits_s")
            / look_up(folder / design, "shortest_first.csv", rows + MAIN, "time_all_splits_s"))


def slowest_split(folder, measure, design=""):
    return split_costs(folder / design, measure, MAIN, "time_s").max()


def fastest_random_split(folder, measure):
    return split_costs(folder, measure, RANDOM, "time_s").min()


def splits_over_60_s(folder, measure, design):
    return (split_costs(folder / design, measure, MAIN, "time_s") > 60).sum()


def closed_gap(folder, measure):
    """Percentage of the time between random selection and the time oracle that CoverageML saves."""
    random, main, oracle = (split_costs(folder, measure, m, "time_s") for m in (RANDOM, MAIN, ORACLE))
    return 100 * np.median((random - main) / (random - oracle))


def reduction_of_suite(folder, measure, passing):
    """Tests in the full suite, or passing tests in it, relative to the tests that alpha=0 needs."""
    needed = split_costs(folder, measure, "CoverageML (alpha=0)", "tests")
    available = passing_tests(measure) if passing == "passing" else np.full(len(needed), 102)
    return np.median(available[:len(needed)] / needed)


@lru_cache(None)
def passing_tests(measure):
    """Default-input tests of each split that pass within the recording limit, without the limit of 60 s."""
    from coverageml.evaluation import FIRST_SEED, make_split
    runs = recorded(measure)[0]
    runs = runs[(runs.workload_set == "evaluation") & (runs.input_divisor == 1) & (runs.outcome == "PASS")]
    return np.array([runs.configuration.isin(make_split(measure, FIRST_SEED + i).unseen).sum() for i in range(100)])


def passing_defaults(folder, measure):
    return np.median(passing_tests(measure))


# ---- values from the dataset ----

@lru_cache(None)
def recorded(measure):
    from coverageml.data import read_runs
    return read_runs(measure)


def runs_in_dataset(folder, measure, workload_set, outcome):
    runs = recorded(measure)[0]
    keep = (runs.workload_set == workload_set) | (workload_set == "all")
    return (keep & ((runs.outcome == outcome) | (outcome == "all"))).sum()


def pass_share(folder, workload_set, kind):
    runs = recorded("total")[0]
    runs = runs[((runs.workload_set == workload_set) & (runs.type == kind)) | (workload_set == "all")]
    return 100 * (runs.outcome == "PASS").mean()


def runs_of_kind(folder, workload_set, kind):
    runs = recorded("total")[0]
    return ((runs.workload_set == workload_set) & (runs.type == kind)).sum()


def passing_lines(measure, workload_set):
    runs, lines = recorded(measure)
    return lines[((runs.workload_set == workload_set) & (runs.outcome == "PASS")).to_numpy()]


def lines_reached(folder, measure, workload_set):
    return passing_lines(measure, workload_set).any(axis=0).sum()


def mean_coverage(folder, measure):
    lines = passing_lines(measure, "development")
    return 100 * lines[:, lines.any(axis=0)].mean()


def lines_by_frequency(folder, kind):
    share = passing_lines("total", "evaluation").mean(axis=0)
    return (share == 1).sum() if kind == "always" else ((share > 0) & (share < 0.1)).sum()


def workload_similarity(folder):
    """Median Jaccard similarity between the post-reset lines of two development workloads."""
    runs, lines = recorded("post_reset")
    keep = ((runs.workload_set == "development") & (runs.outcome == "PASS")).to_numpy()
    sets = np.array([lines[keep & (runs.workload == w).to_numpy()].any(axis=0) for w in sorted(set(runs.workload[keep]))])
    sets = sets.astype(int)
    common, size = sets @ sets.T, sets.sum(axis=1)
    return np.median((common / (size[:, None] + size - common))[np.triu_indices(len(sets), 1)])


def failure_rate_auc(folder):
    """Pass/fail AUC on unseen configurations if every run is predicted by the failure rate of its workload."""
    from sklearn.metrics import roc_auc_score
    from prediction import FOLDS, load
    d = load()
    stored = pd.read_csv(FOLDS).set_index(["held_out", "group"]).loc["configurations"].failure
    fold, score = stored.loc[d.configuration].to_numpy(), np.zeros(len(d.failed))
    for i in np.where(d.finished)[0]:
        known = d.failed[d.finished & (d.workload == d.workload[i]) & (fold != fold[i])]
        score[i] = (known.sum() + 0.5) / (len(known) + 1)
    return roc_auc_score(d.failed[d.finished], score[d.finished])


@lru_cache(None)
def three_configurations(measure):
    """Time of all tests on three training configurations and the time saved with them, for the 60 splits of Fig. 8."""
    from coverageml.evaluation import FIRST_SEED, baseline_costs, coverageml_cost, make_split
    result = []
    for i in range(60):
        s = make_split(measure, FIRST_SEED + i, workloads=17)
        random = baseline_costs(s)[RANDOM]
        order = s.rng.permutation(sorted(set(s.training.configuration)))
        s.training = s.training.take(np.isin(s.training.configuration, order[:3]))
        result.append((s.training.time.sum(), random[1, 1] - coverageml_cost(s, seed=i)[1, 1]))
    return np.median(result, axis=0)


def training_cost(folder, measure):
    return three_configurations(measure)[0]


def time_saved(folder, measure):
    return three_configurations(measure)[1]


def example_gain(folder, workload, state):
    """Expected gain of a test selected later in the worked example, before and after the first test."""
    from coverageml import Parameters
    from coverageml.evaluation import FIRST_SEED, coverageml_steps, make_split, predict
    s = make_split("post_reset", FIRST_SEED + 76)
    probability, runtime = predict(s)
    weight = np.ones(probability.shape[1])
    if state == "after":
        step = next(coverageml_steps(s, seed=76, prediction=(probability, runtime)))
        weight = np.where(step.coverage, 0, 1 - Parameters().miss_factor * probability[step.test])
    steps = table(folder / "worked_example.csv")
    configuration = steps[steps.workload == workload].configuration.iloc[0]
    return (probability @ weight)[(s.candidates.workload == workload)
                                  & (s.candidates.configuration == configuration)].item()


def example_random(folder, column):
    result = table(folder / "closure_splits.csv")
    result = result[(result.coverage == "post_reset") & (result.split == 76) & (result.target == 0.99)
                    & (result.method == RANDOM)]
    return result[column].iloc[0]


# ---- extremes and ratios of result files ----

def ratio(folder, source, rows, numerator, denominator):
    return look_up(folder, source, rows, numerator) / look_up(folder, source, rows, denominator)


def lowest_forest_advantage(folder, column):
    """Smallest median improvement over all isolation forest variants with the runtime in the score."""
    r = table(folder / "forest_variants" / "closure_improvement.csv")
    return r[r.compared_with.str.startswith("Isolation forest, runtime")][column].min()


def online_sensitivity(folder, measure, kind):
    """Lowest or highest speedup if one constant of Eq. (14) is halved or doubled."""
    r = table(folder / "no_training_sensitivity.csv")
    r = r[(r.workloads == "evaluation kernels") & (r.coverage == measure) & r.method.str.contains(" x")]
    return r.speedup.agg(kind)


def optimism(folder, kind):
    """Predicted minus observed hit rate between 0.4 and 0.7, both measures."""
    r = table(folder / "reliability.csv")
    r = r[(r.line_model == "CoverageML") & r.predicted.between(0.4, 0.7)]
    return (r.predicted - r.observed).agg(kind)


def possible_gain(folder):
    """How much more expected coverage another order could give for any number of tests, in percent."""
    r = table(folder / "guarantee.csv")
    return 100 * (1 / r[(r.alpha == 0.35) & (r.over_splits == "minimum")].tests_min.min() - 1)


def vortex_lines(folder, kind):
    """Smallest or largest number of coverage points in a Vortex configuration."""
    from coverageml.data import line_presence
    return getattr(np, kind)([present.sum() for present in line_presence().values()])


def missing_lines(folder, design):
    path = f"{design}/characteristics.csv"
    return look_up(folder, path, "property=lines", "total") - look_up(folder, path, "property=lines_built_min", "total")


def agrees(printed, value, comparison):
    text = printed.replace(",", "")
    decimals = len(text.split(".")[1]) if "." in text else 0
    if comparison == "at least":        # a lower limit in the text, rounded down
        return 0 <= value - float(text) + STORED_DIGITS < 10 ** -decimals
    return abs(float(text) - value) <= 0.5 * 10 ** -decimals + STORED_DIGITS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--report", type=Path, help="write all printed and calculated values to this CSV file")
    args = parser.parse_args()
    claims = pd.read_csv(ROOT / "reference" / "manuscript_claims.csv", dtype=str, keep_default_na=False)
    values, different, unchecked = [], [], []
    for claim in claims.itertuples():
        try:
            if claim.source.startswith("computed:"):
                name, _, text = claim.source[9:].partition("(")
                arguments = [a for a in text.rstrip(")").split(" / ") if a]
                value = float(globals()[name](args.output, *arguments))
            else:
                value = look_up(args.output, claim.source, claim.rows, claim.column) * float(claim.scale or 1)
        except FileNotFoundError as error:
            value = np.nan
            unchecked.append(f"not checked {claim.place}, {claim.quantity}: no file {Path(error.filename).name}")
        else:
            if not agrees(claim.printed, value, claim.comparison):
                different.append(f"DIFFERENT   {claim.place}, {claim.quantity}: {value:g}, printed {claim.printed}")
        values.append(value)
    if args.report:
        claims.assign(value=np.round(values, 4)).to_csv(args.report, index=False, lineterminator="\n")
    for place, rows in claims.groupby("place", sort=False):
        print(f"{place:24s} {len(rows):4d} numbers")
    for line in unchecked + different:
        print(line)
    print(f"{len(claims) - len(different) - len(unchecked)} of {len(claims)} printed numbers agree with the results, "
          f"{len(different)} differ, {len(unchecked)} were not checked because a result file is missing.")
    sys.exit(bool(different))


if __name__ == "__main__":
    main()
