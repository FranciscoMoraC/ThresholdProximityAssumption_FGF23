"""Redraw the classification confusion matrices for the paper.

Same data as the confusion-matrix cell of 03_Classification.ipynb (test predictions of the ten
repetitions, summed per threshold and model), drawn at one IEEE column (3.5 in)
so that the text stays legible:
- one row per threshold and one column per classifier, labelled once at the
  edges instead of in every panel;
- counts written in each cell, and shading given by the proportion within each
  true class (specificity and recall on the diagonal), on one 0-1 scale shared
  by all panels, so that panels can be compared by eye.

Run from the repository root, after 03_Classification.ipynb:
    python figures/confusion_matrices.py <output.pdf> [cmap] [shading]

cmap defaults to "Blues". shading is "rates" (default: proportion within each true
class, one 0-1 scale for all panels) or "counts" (each panel scaled to its own
counts and text coloured as sklearn's ConfusionMatrixDisplay does). With
"viridis counts" the colours are those of the notebook figure.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

PREDICTIONS = Path("results/classification/test_predictions.csv")
GAMMAS = [200, 260, 360]
MODELS = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "ElasticNet": "ElasticNet"}
CLASS_LABELS = ["Low", "High"]


def text_color(cmap, rate):
    """Black or white, whichever reads better on the cell colour for this rate."""
    red, green, blue, _ = plt.get_cmap(cmap)(rate)
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "black" if luminance > 0.5 else "white"


def main(output, cmap="Blues", shading="rates"):
    predictions = pd.read_csv(PREDICTIONS)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

    fig, axes = plt.subplots(len(GAMMAS), len(MODELS), figsize=(3.5, 3.3),
                             sharex=True, sharey=True)
    for i, gamma in enumerate(GAMMAS):
        for j, (model, model_label) in enumerate(MODELS.items()):
            ax = axes[i, j]
            group = predictions[(predictions.gamma == gamma) & (predictions.model == model)]
            counts = confusion_matrix(group.y_true, group.y_pred, labels=[0, 1])
            rates = counts / counts.sum(axis=1, keepdims=True)

            if shading == "rates":
                ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
                colors = {cell: text_color(cmap, rates[cell]) for cell in np.ndindex(counts.shape)}
            else:
                # As ConfusionMatrixDisplay: colour scaled to this panel's counts, and
                # text in the colour of the opposite end of the colour map
                ax.imshow(counts, cmap=cmap)
                middle = (counts.max() + counts.min()) / 2
                colormap = plt.get_cmap(cmap)
                colors = {cell: colormap(1.0) if counts[cell] < middle else colormap(0.0)
                          for cell in np.ndindex(counts.shape)}
            for (r, c), count in np.ndenumerate(counts):
                ax.text(c, r, str(count), ha="center", va="center", fontsize=8,
                        color=colors[r, c])

            ax.set_xticks([0, 1], CLASS_LABELS)
            ax.set_yticks([0, 1], CLASS_LABELS)
            ax.tick_params(length=0, pad=2)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(model_label, pad=4)
            if j == 0:
                ax.set_ylabel(f"$\\gamma$ = {gamma}\nTrue", labelpad=2)
            if i == len(GAMMAS) - 1:
                ax.set_xlabel("Predicted", labelpad=2)
            print(gamma, model, "TN FP FN TP =", counts.ravel())

    fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.4)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:4])
