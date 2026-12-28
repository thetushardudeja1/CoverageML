"""Compare the files in output/ with the reference results in results/."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 0.002       # relative; library versions change the last digits of random forests


def compare(reference, result):
    """Return (compared values, list of differences). Methods missing from the result are not compared."""
    text = [c for c in reference if reference[c].dtype == object]
    if "method" in text:
        reference = reference[reference.method.isin(result.method)].reset_index(drop=True)
    if "compared_with" in text:
        reference = reference[reference.compared_with.isin(result.compared_with)].reset_index(drop=True)
    if list(reference.columns) != list(result.columns) or len(reference) != len(result):
        return 0, ["different rows or columns"]
    if not reference[text].equals(result[text]):
        return 0, ["different row labels"]
    numbers = [c for c in reference if c not in text]
    a, b = reference[numbers].to_numpy(float), result[numbers].to_numpy(float)
    wrong = ~np.isclose(a, b, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True)
    return a.size, [f"row {i}, {numbers[j]}: {b[i, j]:g} instead of {a[i, j]:g}" for i, j in zip(*np.where(wrong))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=("vortex", "nyuzi", "ibex"), default="vortex")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = "" if args.design == "vortex" else args.design
    args.output = args.output or ROOT / "output" / folder
    failed = False
    references = sorted((ROOT / "results" / folder).glob("*.csv"))
    if not references:
        sys.exit("The folder results/ contains no reference results.")
    for path in references:
        if not (args.output / path.name).exists():
            print(f"missing    {path.name}")
            failed = True
            continue
        count, differences = compare(pd.read_csv(path), pd.read_csv(args.output / path.name))
        print(f"{'DIFFERENT' if differences else 'same':10s} {path.name} ({count} values)")
        for text in differences[:5]:
            print(f"           {text}")
        failed = failed or bool(differences)
    print("Some results differ from the reference." if failed else "All results agree with the reference.")
    sys.exit(failed)
