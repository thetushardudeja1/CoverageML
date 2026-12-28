"""Prediction of failures, IPC and total coverage on the development workloads (Table III, Figs. 3 and 9a)."""
from pathlib import Path
from types import SimpleNamespace

from common import options, save

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from coverageml.data import hardware, read_runs

CALIBRATION_RUNS = (0, 5, 10)
# Five folds with nearly equal numbers of runs, from GroupKFold of scikit-learn. GroupKFold orders groups of equal size
# differently on different processors, so the assignment is stored.
FOLDS = Path(__file__).resolve().parent / "cross_validation_folds.csv"


def cross_validate(model, x, y, rows, fold):
    """Out-of-fold predictions. All runs of one group are in the same fold."""
    prediction = np.zeros(len(y))
    for number in np.unique(fold[rows]):
        train, test = rows[fold[rows] != number], rows[fold[rows] == number]
        fitted = model().fit(x[train], y[train])
        if hasattr(fitted, "predict_proba"):
            prediction[test] = fitted.predict_proba(x[test])[:, 1]
        else:
            prediction[test] = fitted.predict(x[test])
    return prediction[rows]


def shap_groups(model, x, y, workloads):
    """Mean |SHAP value| of the workload, hardware and input-size features."""
    import shap
    sample = x[np.random.default_rng(0).permutation(len(x))[:400]]
    values = shap.TreeExplainer(model.fit(x, y)).shap_values(sample)
    values = values[1] if isinstance(values, list) else values
    if values.ndim == 3:        # newer SHAP versions: samples x features x classes
        values = values[:, :, 1]
    parts = {"workload": slice(0, workloads), "hardware": slice(workloads, workloads + 8),
             "input_size": slice(workloads + 8, None)}
    return {name: np.abs(values[:, part].sum(axis=1)).mean() for name, part in parts.items()}


def load():
    """Development runs with the features and targets of the three prediction tasks."""
    table, coverage = read_runs("total")
    keep = (table.workload_set == "development").to_numpy()
    table, coverage = table[keep].reset_index(drop=True), coverage[keep]
    workload = table.workload.to_numpy(str)
    configuration = table.configuration.to_numpy(str)
    names = sorted(set(workload))

    passed = (table.outcome == "PASS").to_numpy()
    finished = (table.outcome != "TIMEOUT").to_numpy()
    failed = (~passed).astype(int)
    ipc = (table.instructions / table.cycles).to_numpy()
    has_ipc = passed & np.isfinite(ipc)
    log_ipc = np.log(np.where(has_ipc, ipc, 1))
    percent = 100 * coverage[:, coverage.any(axis=0)].mean(axis=1)

    identity = (workload[:, None] == np.array(names)).astype(float)
    settings, _ = hardware(configuration)
    size = np.log2(table.input_divisor.to_numpy(float))[:, None]
    kind = (table.type == "OpenCL").to_numpy(float)[:, None]
    known = np.column_stack([identity, settings, size])
    unknown = np.column_stack([settings, size, kind])       # an unseen workload has no known identity
    return SimpleNamespace(table=table, names=names, workload=workload, configuration=configuration, passed=passed,
                           finished=finished, failed=failed, ipc=ipc, has_ipc=has_ipc, log_ipc=log_ipc, percent=percent,
                           identity=identity, known=known, unknown=unknown)


def accuracy(d, x, fold, jobs):
    """Accuracy of the three tasks for one division into folds. fold maps each task to the fold of every run."""
    def classifier():
        return RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=jobs)

    def regressor():
        return RandomForestRegressor(400, min_samples_leaf=2, random_state=0, n_jobs=jobs)

    r1, r2, r3 = np.where(d.finished)[0], np.where(d.has_ipc)[0], np.where(d.passed)[0]
    failure = cross_validate(classifier, x, d.failed, r1, fold["failure"])
    speed = np.exp(cross_validate(regressor, x, d.log_ipc, r2, fold["ipc"]))
    lines = cross_validate(regressor, x, d.percent, r3, fold["coverage"])
    correct = ((failure > 0.5) == d.failed[r1])[np.argsort(-np.abs(failure - 0.5), kind="stable")]
    return {"failure_auc": roc_auc_score(d.failed[r1], failure),
            "failure_accuracy": correct.mean(), "accuracy_most_confident_half": correct[:len(correct) // 2].mean(),
            "ipc_r2": r2_score(d.ipc[r2], speed),
            "coverage_r2": r2_score(d.percent[r3], lines), "coverage_error": mean_absolute_error(d.percent[r3], lines)}


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    d = load()
    names, workload, configuration = d.names, d.workload, d.configuration
    passed, finished, failed, has_ipc = d.passed, d.finished, d.failed, d.has_ipc
    ipc, percent, identity, known, unknown = d.ipc, d.percent, d.identity, d.known, d.unknown

    held_out = {"random simulations": np.random.default_rng(0).permutation(len(d.table)) % 5,
                "configurations": configuration, "workloads": workload}
    stored = pd.read_csv(FOLDS).set_index(["held_out", "group"])
    rows = []
    for name, groups in held_out.items():
        fold = {part: groups if name == "random simulations" else stored.loc[name][part].loc[groups].to_numpy()
                for part in ("failure", "ipc", "coverage")}
        rows.append({"held_out": name, **accuracy(d, unknown if name == "workloads" else known, fold, args.jobs)})
    save(pd.DataFrame(rows), "prediction", args.output)

    def calibrated_auc(name, runs, seed):
        """Failure prediction for one held-out workload after a few of its runs are known."""
        rng = np.random.default_rng(seed)
        target, others = np.where(finished & (workload == name))[0], np.where(finished & (workload != name))[0]
        calibration = rng.choice(target, runs, replace=False)
        rest = np.setdiff1d(target, calibration)
        if len(set(failed[rest])) < 2:
            return np.nan
        # the identity of the held-out workload lets the model use its calibration runs
        x = np.column_stack([unknown, identity[:, names.index(name)]])
        weight = np.r_[np.ones(len(others)), np.full(runs, len(others) / (4 * runs) if runs else 1)]
        train = np.r_[others, calibration]
        model = RandomForestClassifier(300, min_samples_leaf=2, random_state=seed, n_jobs=args.jobs)
        model.fit(x[train], failed[train], weight)
        return roc_auc_score(failed[rest], model.predict_proba(x[rest])[:, 1])

    eligible = [n for n in names if failed[finished & (workload == n)].sum() >= 10
                and passed[finished & (workload == n)].sum() >= 10]
    rows = []
    for runs in CALIBRATION_RUNS:
        auc = {n: np.nanmean([calibrated_auc(n, runs, seed) for seed in range(5 if runs else 1)]) for n in eligible}
        rows.append({"calibration_runs": runs, "mean_auc": np.mean(list(auc.values())),
                     "standard_deviation": np.std(list(auc.values()), ddof=1), **auc})
    save(pd.DataFrame(rows), "calibration", args.output)

    small = dict(n_estimators=120, min_samples_leaf=2, random_state=0, n_jobs=args.jobs)
    rows = [{"model": label, **shap_groups(model, known[r], y[r], len(names))} for label, model, y, r in (
        ("failure", RandomForestClassifier(**small), failed, finished),
        ("IPC", RandomForestRegressor(**small), ipc, has_ipc),
        ("total coverage", RandomForestRegressor(**small), percent, passed))]
    save(pd.DataFrame(rows), "feature_contributions", args.output)
