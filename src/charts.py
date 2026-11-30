"""Charts redrawn for the A3 poster.

The cleaning and evaluation charts are fine on screen, but their text gets
tiny once they are shrunk onto the poster. Here every figure is drawn at
the exact size (in cm) it will have on the poster, with 12pt text, so
nothing on the printed page is smaller than 12pt.

    python main.py charts
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import ConfusionMatrixDisplay

from src.cleaning import CLEAN_FILE, FLEX_LIMIT
from src.config import FIGURES_DIR, TABLES_DIR
from src.data import load_data

CM = 1 / 2.54   # matplotlib wants inches

# poster colours: dark grey for normal bars, orange for highlights
DARK = "#37474F"
ACCENT = "#E8702A"

# widths in cm, must match the boxes in the poster layout
WIDE = 12.6
NARROW = 6.4

# only used inside main(), so the other charts in the project keep the default style
POSTER_STYLE = {
    "font.size": 12,
    "font.family": "Calibri",
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def need(path, step):
    if not Path(path).exists():
        raise FileNotFoundError(f"{Path(path).name} not found - run `python main.py {step}` first")
    return path


def cleaning_chart(raw, clean, out_file):
    fig, axes = plt.subplots(1, 2, figsize=(WIDE * CM, 4.4 * CM))
    _, _, bars = axes[0].hist(raw["material_flexibility"].dropna(), bins=30, color=DARK, edgecolor="white")
    for bar in bars:
        if bar.get_x() > FLEX_LIMIT:
            bar.set_color(ACCENT)
    axes[0].annotate("2 values\nof 91.16", xy=(91, 3), xytext=(60, 60), color=ACCENT,
                     fontweight="bold", arrowprops=dict(arrowstyle="->", color=ACCENT))
    axes[0].set_title("Before cleaning", fontweight="bold")
    axes[0].set_ylabel("City blocks")

    axes[1].hist(clean["material_flexibility"].dropna(), bins=30, color=DARK, edgecolor="white")
    axes[1].set_title("After cleaning", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("material_flexibility")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


def confusion_chart(scores, out_file):
    cm = np.array([[scores["tn"], scores["fp"]], [scores["fn"], scores["tp"]]])
    cmap = LinearSegmentedColormap.from_list("poster", ["#FFFFFF", DARK])

    fig, ax = plt.subplots(figsize=(NARROW * CM, 6.0 * CM))
    ConfusionMatrixDisplay(cm, display_labels=["No failure", "Failure"]).plot(
        ax=ax, colorbar=False, cmap=cmap, text_kw={"fontsize": 16, "fontweight": "bold"})
    ax.set_xticklabels(["No\nfailure", "Failure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test set (n={cm.sum()})", fontweight="bold")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


def importance_chart(imp, out_file):
    imp = imp.sort_values()
    colours = [ACCENT if v == imp.max() else DARK for v in imp.values]
    fig, ax = plt.subplots(figsize=(WIDE * CM, 6.2 * CM))
    ax.barh(imp.index, imp.values, color=colours)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Drop in test F1 when the variable is shuffled")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_data()
    clean = pd.read_csv(need(CLEAN_FILE, "clean"))
    scores = json.loads(need(TABLES_DIR / "test_scores.json", "evaluate").read_text())
    imp = pd.read_csv(need(TABLES_DIR / "feature_importance.csv", "evaluate"), index_col=0)["F1 drop"]

    with plt.rc_context(POSTER_STYLE):
        cleaning_chart(raw, clean, FIGURES_DIR / "poster_cleaning.png")
        confusion_chart(scores, FIGURES_DIR / "poster_confusion_matrix.png")
        importance_chart(imp, FIGURES_DIR / "poster_importance.png")
    print("Saved the three poster charts")


if __name__ == "__main__":
    main()
