#Module that creates graphs of the results of the card detection and classification pro

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyfonts import load_google_font

spectral_reg = load_google_font("Spectral")
spectral_bold = load_google_font("Spectral", weight="bold")


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "output" / "timings.csv"
PLOT_DIR = ROOT / "plots"

GAMES = [
    "Blackjack",
    "EZ Baccarat",
    "Pai Gow Poker",
    "Unknown",
]

METRICS = {
    "det_f1": "Detection F1",
    "grouping_accuracy": "Grouping Accuracy",
    "exact_hand_rate": "Exact Hand Rate",
    "game_correct": "Game Accuracy",
}


def load_results(csv_path, split="dev"):
    """Load evaluation results from run_configs.py."""

    with open(csv_path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if split:
        rows = [r for r in rows if r["split"] == split]

    for row in rows:
        for field in METRICS:
            row[field] = float(row[field]) if row[field] else None

    return rows


def plot_config_comparison(rows, save_path=None):
    """Compare evaluation metrics across configurations."""

    configs = defaultdict(list)

    for row in rows:
        configs[row["config"]].append(row)

    names = sorted(configs)

    values = {
        metric: [
            np.mean([
                r[metric] for r in configs[name]
                if r[metric] is not None
            ]) if any(
                r[metric] is not None for r in configs[name]
            ) else np.nan
            for name in names
        ]
        for metric in METRICS
    }

    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(max(12, len(names) * 0.8), 7))

    for i, (metric, label) in enumerate(METRICS.items()):
        ax.bar(
            x + (i - 1.5) * width,
            values[metric],
            width,
            label=label,
        )

    ax.set_title("Evaluation Metrics by Configuration")
    ax.set_ylabel("Score")
    ax.set_xlabel("Configuration")
    ax.set_ylim(0, 1.05)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")



def plot_confusion_matrix(rows, config="baseline",
                          save_path=None, normalize=False):
    """Visualize game classification results for one configuration."""

    selected = [r for r in rows if r["config"] == config]

    if not selected:
        raise ValueError(f"No results found for config: {config}")

    matrix = np.zeros((len(GAMES), len(GAMES)), dtype=int)

    for row in selected:
        truth = row["true_game"]
        predicted = row["pred_game"]

        if truth in GAMES and predicted in GAMES:
            i = GAMES.index(truth)
            j = GAMES.index(predicted)
            matrix[i, j] += 1

    if normalize:
        totals = matrix.sum(axis=1, keepdims=True)
        display = np.divide(
            matrix,
            totals,
            out=np.zeros_like(matrix, dtype=float),
            where=totals != 0,
        )
    else:
        display = matrix

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(display, cmap="Reds")

    ax.set_xticks(range(len(GAMES)))
    ax.set_yticks(range(len(GAMES)))

    ax.set_xticklabels(GAMES, rotation=30, ha="right", fontproperties=spectral_reg, fontsize = 13)
    ax.set_yticklabels(GAMES, fontproperties=spectral_reg, fontsize = 13)

    ax.set_xlabel("Predicted Game", font=spectral_bold, fontsize = 14)
    ax.set_ylabel("Actual Game", font=spectral_bold, fontsize = 14)
    ax.set_title(f"Game Classification Confusion Matrix ({config})", font=spectral_bold, fontsize = 15)

    for i in range(len(GAMES)):
        for j in range(len(GAMES)):
            value = display[i, j]

            label = f"{value:.1%}" if normalize else str(int(value))

            ax.text(
                j, i, label,
                ha="center",
                va="center",
                color="white" if value > display.max() * 0.5 else "black",
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")


def plot_clustering_performance():

    methods = [
        "Original DBSCAN",
        "Tuned DBSCAN",
        "Adaptive DBSCAN",
        "Complete linkage",
        "Average linkage"
    ]

    game_accuracy = [10.5, 47.4, 52.6, 68.4, 73.7]
    detection_f1 = [94.6, 94.6, 94.6, 94.6, 94.6]

    plot_dir = Path("evaluation/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Game classification accuracy
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, game_accuracy, color="red")

    plt.ylabel("Game Classification Accuracy (%)", font=spectral_bold, fontsize=14)
    plt.xlabel("Clustering Method", font=spectral_bold, fontsize=14)
    plt.title("Game Classification Performance by Clustering Method", font=spectral_bold, fontsize=18)
    plt.ylim(0, 100)
    plt.xticks(rotation=20, ha="right", fontproperties=spectral_reg)

    for bar, value in zip(bars, game_accuracy):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value}%",
            ha="center",
            fontproperties=spectral_reg,
        )

    plt.tight_layout()
    plt.savefig(plot_dir / "clustering_game_accuracy.png")
    plt.close()

    # Detection F1 stability
    plt.figure(figsize=(10, 6))
    plt.bar(methods, detection_f1)

    plt.ylabel("Detection F1 (%)", font = spectral_bold, fontsize = 14)
    plt.xlabel("Clustering Method", font = spectral_bold, fontsize = 14)
    plt.title("Card Detection Performance Across Clustering Experiments", font = spectral_bold, fontsize = 18)
    plt.ylim(0, 100)
    plt.xticks(rotation=20, ha="right", fontproperties = spectral_reg, fontsize = 13)

    plt.tight_layout()
    plt.savefig(plot_dir / "clustering_detection_f1.png")
    plt.close()



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", default=str(CSV_PATH))
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--normalize", action="store_true")

    args = parser.parse_args()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_results(args.csv, args.split)

    if not rows:
        raise SystemExit("No evaluation results found.")

    plot_config_comparison(
        rows,
        PLOT_DIR / "config_comparison.png",
    )

    plot_confusion_matrix(
        rows,
        config=args.config,
        save_path=PLOT_DIR / f"confusion_{args.config}.png",
        normalize=args.normalize,
    )

    plot_clustering_performance()

if __name__ == "__main__":
    main()
