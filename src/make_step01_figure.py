"""Create the target-availability summary used in the project README."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "step01"
    / "neurips-open-polymer-prediction-2025"
    / "train.csv"
)
OUTPUT_PATH = ROOT / "figures" / "step01-target-availability.png"
TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Follow the data download instructions in README.md."
        )

    train = pd.read_csv(DATA_PATH)
    observed = train[TARGETS].notna().sum()
    missing_rate = train[TARGETS].isna().mean().mul(100)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)

    y = list(range(len(TARGETS)))
    colors = ["#277DA1", "#43AA8B", "#90BE6D", "#F9C74F", "#F8961E"]

    axes[0].barh(y, observed.values, color=colors, height=0.62)
    axes[0].set_yticks(y, TARGETS)
    axes[0].invert_yaxis()
    axes[0].set_title("Observed labels")
    axes[0].set_xlabel("Polymers with a non-missing value")
    axes[0].grid(axis="x", color="#D9E2EC", linewidth=0.8)
    axes[0].set_axisbelow(True)
    for index, value in enumerate(observed.values):
        axes[0].text(
            value + max(observed.max() * 0.015, 25),
            index,
            f"{value:,}",
            va="center",
            fontsize=9,
        )

    axes[1].barh(y, missing_rate.values, color=colors, height=0.62)
    axes[1].set_yticks(y, TARGETS)
    axes[1].invert_yaxis()
    axes[1].set_title("Missing rate")
    axes[1].set_xlabel("Missing values (%)")
    axes[1].set_xlim(0, 100)
    axes[1].grid(axis="x", color="#D9E2EC", linewidth=0.8)
    axes[1].set_axisbelow(True)
    for index, value in enumerate(missing_rate.values):
        axes[1].text(
            value + 1.5,
            index,
            f"{value:.1f}%",
            va="center",
            fontsize=9,
        )

    fig.suptitle(
        "Step 01 target availability across 7,973 polymers",
        fontsize=14,
        fontweight="bold",
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

