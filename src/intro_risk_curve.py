"""Motivation figure for the paper introduction: P(MACE-30d | FGF-23 > t) as a function of t.

For each threshold t, the curve is the observed 30-day MACE rate among the patients
whose FGF-23 exceeds t. It is a cumulative curve, so it
smooths the risk and is only used as motivation; gamma itself is chosen in
02_Gamma_Selection.

Usage (from the project root):
    python -m src.intro_risk_curve
    python -m src.intro_risk_curve --data other.csv --output figure.pdf
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.nac_preprocessing as nac

DEFAULT_DATA = Path("data/outputs/NAC_BASE_259_COMPLETA_initial_cleaning.csv")
DEFAULT_OUTPUT = Path("results/gamma_selection/mace30_risk_above_threshold.pdf")
OUTCOME = "ECV30dias"
POSITIVE, NEGATIVE = "Sí", "No"
THRESHOLDS = np.arange(0, 801, 10)
N_LABEL_THRESHOLDS = [0, 200, 400, 600, 800]  # where the number of patients above t is printed


def load_cohort(path):
    """Return FGF-23 and the binary 30-day MACE outcome for patients with both known."""
    raw = nac.drop_rows_without_target(pd.read_csv(path, low_memory=False))
    outcome = raw[OUTCOME].dropna()
    unexpected = set(outcome.unique()) - {POSITIVE, NEGATIVE}
    assert not unexpected, f"{OUTCOME}: unexpected values {unexpected}"
    fgf = raw.loc[outcome.index, nac.TARGET].to_numpy()
    return fgf, (outcome == POSITIVE).to_numpy().astype(int)


def risk_above_thresholds(fgf, y, thresholds):
    """Observed MACE rate and patient count above each threshold."""
    n = np.array([(fgf > t).sum() for t in thresholds])
    events = np.array([y[fgf > t].sum() for t in thresholds])
    return pd.DataFrame({"threshold": thresholds, "n": n, "events": events,
                         "risk": events / n})


def plot_risk_curve(curve):
    """Single-column IEEE figure (3.5 in wide) of the cumulative risk curve."""
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "stix",
                         "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.5, 2.2))

    ax.plot(curve.threshold, curve.risk, color="#2a6fb0", linewidth=1.5)

    # Number of patients above t: the curve gets noisier as fewer patients remain
    for t in N_LABEL_THRESHOLDS:
        n = curve.loc[curve.threshold == t, "n"].item()
        ax.annotate(f"n={n}", xy=(t, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color="0.35")

    ax.set(xlim=(curve.threshold.min(), curve.threshold.max()), ylim=(0, None),
           xlabel=r"FGF-23 threshold $t$ (RU/mL)",
           ylabel=r"$P(\mathrm{MACE}_{30d} \mid \mathrm{FGF\text{-}23} > t)$")
    ax.grid(color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    fgf, y = load_cohort(args.data)
    curve = risk_above_thresholds(fgf, y, THRESHOLDS)
    fig = plot_risk_curve(curve)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"{y.sum()} events / {len(y)} patients; figure saved to {args.output}")


if __name__ == "__main__":
    main()
