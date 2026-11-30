"""Charts redrawn for the A3 poster.

The cleaning and evaluation charts are fine on screen, but their text gets
tiny once they are shrunk onto the poster. Here every figure is drawn at
the exact size (in cm) it will have on the poster, with 12pt text, so
nothing on the printed page is smaller than 12pt.

    python main.py charts
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.cleaning import CLEAN_FILE, FLEX_LIMIT
from src.config import FIGURES_DIR
from src.data import load_data

CM = 1 / 2.54   # matplotlib wants inches

# poster colours: dark grey for normal bars, orange for highlights
DARK = "#37474F"
ACCENT = "#E8702A"

# widths in cm, must match the boxes in the poster layout
WIDE = 12.6

plt.rcParams.update({
    "font.size": 12,
    "font.family": "Calibri",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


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


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_data()
    clean = pd.read_csv(need(CLEAN_FILE, "clean"))

    cleaning_chart(raw, clean, FIGURES_DIR / "poster_cleaning.png")
    print("Saved the poster cleaning chart")


if __name__ == "__main__":
    main()
