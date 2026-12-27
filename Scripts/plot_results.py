"""Generate learning curves and evaluation comparison plots from results/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plotting import plot_learning_curves


def discover_run_groups(results_dirs: List[Path]) -> Dict[str, List[Path]]:
    """Group eval_metrics.csv files by (algo, reward_mode, density) across seeds."""
    groups: Dict[str, List[Path]] = {}
    for results_dir in results_dirs:
        for eval_csv in sorted(results_dir.glob("*_seed*/eval_metrics.csv")):
            run_name = eval_csv.parent.name
            group_name = run_name.rsplit("_seed", 1)[0]
            groups.setdefault(group_name, []).append(eval_csv)
    return groups


def plot_groups(groups: Dict[str, List[Path]], plots_dir: Path) -> None:
    for metric, ylabel, filename in [
        ("mean_reward", "Mean Evaluation Reward", "learning_curve_reward.png"),
        ("mean_speed", "Mean Speed (m/s)", "learning_curve_speed.png"),
        ("mean_distance", "Mean Distance per Episode (m)", "learning_curve_distance.png"),
        ("collision_rate", "Collision Rate", "learning_curve_collisions.png"),
        ("completion_rate", "Completion Rate", "learning_curve_completion.png"),
        ("mean_near_collisions", "Mean Near-Collision Steps per Episode", "learning_curve_near_collisions.png"),
        ("mean_lane_changes", "Mean Lane Changes per Episode", "learning_curve_lane_changes.png"),
        ("mean_hard_brakes", "Mean Hard Brakes per Episode", "learning_curve_hard_brakes.png"),
    ]:
        out = plot_learning_curves(
            groups,
            plots_dir / filename,
            metric=metric,
            title=f"{ylabel} vs Environment Steps",
            ylabel=ylabel,
        )
        print(f"Saved plot: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot learning curves from training runs.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        nargs="+",
        default=[PROJECT_ROOT / "results"],
        help="One or more directories containing training run folders.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional shared output directory. By default, each results directory gets its own plots subdirectory.",
    )
    args = parser.parse_args()

    if args.plots_dir is not None:
        groups = discover_run_groups(args.results_dir)
        if not groups:
            print(f"No training runs found in {args.results_dir}.")
            return
        plot_groups(groups, args.plots_dir)
        return

    for results_dir in args.results_dir:
        groups = discover_run_groups([results_dir])
        if not groups:
            print(f"No training runs found in {results_dir}.")
            continue
        plot_groups(groups, results_dir / "plots")


if __name__ == "__main__":
    main()
