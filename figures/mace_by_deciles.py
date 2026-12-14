"""Redraw the MACE-by-FGF-23-decile figure for the paper.

Same data, computation and style as the decile figure of 02_Gamma_Selection.ipynb. The only
changes are larger fonts, so that the text stays legible once the figure is shrunk
to one IEEE column (3.5 in), shorter titles and x labels so that they fit at that
size (the caption says that markers are decile medians), and a single y label.

Run from the repository root so that `src` and the data path resolve:
    python figures/mace_by_deciles.py <output.pdf>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path.cwd()))
import src.nac_preprocessing as nac

DATA_PATH = Path("data/outputs/NAC_BASE_259_COMPLETA_initial_cleaning.csv")
OUTCOMES = {"MACE-30d": "ECV30dias", "MACE-1y": "ECV.año"}  # label -> column
POSITIVE, NEGATIVE = "Sí", "No"
N_BINS = 10  # deciles

# The figure is drawn 7 in wide and shrunk to 3.5 in in the paper, so these sizes
# end up at about half: roughly 7 pt for titles and labels and 6.5 pt for ticks
FIGSIZE = (7, 3.2)
FONT_SIZES = {"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
              "xtick.labelsize": 13, "ytick.labelsize": 13}


def binned_risk(fgf, y, n_bins=10):
    """Observed MACE rate in quantile bins of FGF-23, with its 95 % Wilson interval."""
    bins = pd.qcut(fgf, q=n_bins, duplicates="drop")
    grouped = pd.DataFrame({"fgf": fgf, "y": y}).groupby(bins, observed=True)
    table = grouped.agg(fgf_median=("fgf", "median"), n=("y", "size"),
                        events=("y", "sum"), risk=("y", "mean"))
    edges = pd.IntervalIndex(table.index)
    table = table.reset_index(drop=True)
    table["fgf_to"] = edges.right
    table["risk_low"], table["risk_high"] = proportion_confint(table.events, table.n, method="wilson")
    return table


def main(output):
    raw = nac.drop_rows_without_target(pd.read_csv(DATA_PATH, low_memory=False))
    plt.rcParams.update(FONT_SIZES)

    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=FIGSIZE, sharey=True)
    for ax, (label, column) in zip(axes, OUTCOMES.items()):
        values = raw[column].dropna()
        unexpected = set(values.unique()) - {POSITIVE, NEGATIVE}
        assert not unexpected, f"{column}: unexpected values {unexpected}"
        fgf = raw.loc[values.index, nac.TARGET].to_numpy()
        y = (values == POSITIVE).to_numpy().astype(int)

        deciles = binned_risk(fgf, y, n_bins=N_BINS)
        ax.errorbar(deciles.fgf_median, deciles.risk,
                    yerr=[deciles.risk - deciles.risk_low, deciles.risk_high - deciles.risk],
                    fmt="o-", capsize=3)
        for edge in deciles.fgf_to[:-1]:
            ax.axvline(edge, color="grey", linewidth=0.6, linestyle=":")
        ax.set(xscale="log", xlabel="FGF-23 (RU/mL)", title=f"{label} ({y.sum()}/{len(y)})")
        ax.set_xticks([t for t in (20, 50, 100, 200, 500, 1000, 2000)
                       if deciles.fgf_median.min() <= t <= deciles.fgf_median.max()])
        ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        print(label, "events", y.sum(), "patients", len(y))
    axes[0].set_ylabel("Observed P(MACE)")
    plt.tight_layout()
    fig.savefig(output, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
