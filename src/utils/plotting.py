"""Plotting utilities for learning curves and evaluation comparisons."""

from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_learning_curves(
    run_groups: Dict[str, List[Path]],
    output_path: Path,
    metric: str = "mean_reward",
    title: str = "Learning Curves (Evaluation)",
    ylabel: str = "Mean Episode Reward",
) -> Path:
    """Plot mean learning curves with per-step min/max bands across seeds."""
    plt.figure(figsize=(8, 5))

    for label, csv_paths in run_groups.items():
        dfs = []
        for csv_path in csv_paths:
            if not Path(csv_path).exists():
                continue
            df = pd.read_csv(csv_path)
            if metric in df.columns:
                dfs.append(df)
        if not dfs:
            continue
        merged = pd.concat(dfs, ignore_index=True)
        grouped = (
            merged.groupby("step")[metric]
            .agg(["mean", "min", "max"])
            .reset_index()
        )
        steps = grouped["step"].to_numpy()
        mean = grouped["mean"].to_numpy()
        minimum = grouped["min"].to_numpy()
        maximum = grouped["max"].to_numpy()

        plt.plot(steps, mean, label=label, linewidth=2)
        plt.fill_between(steps, minimum, maximum, alpha=0.12)

    if metric in ("collision_rate", "completion_rate"):
        # Add visual margins without labeling values outside the valid rate range.
        plt.ylim(-0.05, 1.05)
        plt.yticks(np.linspace(0.0, 1.0, 6))

    plt.title(title)
    plt.xlabel("Environment Steps")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def plot_metric_bars(
    summary_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str,
    output_path: Path,
    title: str,
    ylabel: str,
) -> Path:
    """Plot grouped bar chart comparing algorithms/rewards across conditions."""
    categories = list(summary_df[x_col].unique())
    hues = list(summary_df[hue_col].unique())
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(hues))

    plt.figure(figsize=(8, 5))
    for i, hue in enumerate(hues):
        sub = summary_df[summary_df[hue_col] == hue].set_index(x_col)
        vals = [float(sub.loc[c, y_col]) if c in sub.index else 0.0 for c in categories]
        offset = (i - (len(hues) - 1) / 2.0) * width
        plt.bar(x + offset, vals, width=width, label=str(hue))

    plt.xticks(x, [str(c) for c in categories])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
