"""Plot held-out final-model performance across algorithms and reward modes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_ORDER = ["default", "efficiency", "traffic_flow", "safety"]
ALGORITHM_ORDER = ["ddqn", "ppo"]
METRICS = [
    ("collision_rate", "Collision rate", "Rate", (0.0, 1.0)),
    ("completion_rate", "Completion rate", "Rate", (0.0, 1.0)),
    ("mean_distance", "Mean distance per episode", "Distance (m)", None),
    ("mean_speed", "Mean speed", "Speed (m/s)", None),
    ("mean_near_collisions", "Near-collision steps per episode", "Steps", None),
    ("mean_hard_brakes", "Hard-braking events per episode", "Events", None),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot final-model metrics with min/max range across training seeds."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "custom_comparison"
        / "final_evaluations"
        / "final_comparison"
        / "final_metrics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "custom_comparison"
        / "final_evaluations"
        / "final_comparison"
        / "final_model_comparison.png",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    x = np.arange(len(REWARD_ORDER))
    bar_width = 0.34
    colors = {"ddqn": "tab:blue", "ppo": "tab:orange"}

    for ax, (metric, title, ylabel, bounds) in zip(axes.flat, METRICS):
        if metric not in data.columns:
            ax.set_visible(False)
            continue
        for algo_index, algo in enumerate(ALGORITHM_ORDER):
            means = []
            lows = []
            highs = []
            for reward_mode in REWARD_ORDER:
                values = data.loc[
                    (data["algo"] == algo) & (data["reward_mode"] == reward_mode),
                    metric,
                ].dropna()
                means.append(float(values.mean()) if not values.empty else np.nan)
                lows.append(float(values.min()) if not values.empty else np.nan)
                highs.append(float(values.max()) if not values.empty else np.nan)

            positions = x + (algo_index - 0.5) * bar_width
            ax.bar(
                positions,
                means,
                bar_width,
                color=colors[algo],
                alpha=0.85,
                label=algo.upper(),
            )
            for position, mean, low, high in zip(positions, means, lows, highs):
                if np.isfinite(mean) and np.isfinite(low) and np.isfinite(high):
                    ax.errorbar(
                        position,
                        mean,
                        yerr=[[mean - low], [high - mean]],
                        fmt="none",
                        ecolor="black",
                        capsize=3,
                        linewidth=1,
                    )

        if bounds is not None:
            ax.set_ylim(-0.05, 1.05)
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(REWARD_ORDER, rotation=20, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Final models on shared held-out episodes (bars: mean across training seeds; whiskers: min–max)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"Saved final-model comparison plot: {args.output}")


if __name__ == "__main__":
    main()
