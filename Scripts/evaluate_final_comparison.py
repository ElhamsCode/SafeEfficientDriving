"""Evaluate all trained final checkpoints under a shared held-out protocol."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SINGLE_EVALUATOR = PROJECT_ROOT / "Scripts" / "evaluate_final_models.py"
ALGORITHMS = ("ddqn", "ppo")
REWARD_MODES = ("default", "efficiency", "traffic_flow", "safety")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate final models for all available algorithms and reward modes."
    )
    parser.add_argument("--training-seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=50_000)
    parser.add_argument("--density", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "custom_comparison" / "final_evaluations" / "final_comparison",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not args.training_seeds:
        parser.error("Provide at least one training seed.")

    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for algo in ALGORITHMS:
        for reward_mode in REWARD_MODES:
            run_root = results_root / ("comparison" if reward_mode == "default" else "custom_comparison")
            group_output = output_dir / f"{algo}_{reward_mode}"
            command = [
                sys.executable,
                str(SINGLE_EVALUATOR),
                "--algo",
                algo,
                "--reward-mode",
                reward_mode,
                "--training-density",
                args.density,
                "--training-seeds",
                *[str(seed) for seed in args.training_seeds],
                "--densities",
                args.density,
                "--episodes",
                str(args.episodes),
                "--eval-seed",
                str(args.eval_seed),
                "--run-root",
                str(run_root),
                "--output-dir",
                str(group_output),
            ]
            print(f"Evaluating {algo} / {reward_mode}", flush=True)
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)

            group_csv = group_output / "final_metrics.csv"
            group_metrics = pd.read_csv(group_csv)
            summaries.append(group_metrics)

    all_metrics = pd.concat(summaries, ignore_index=True)
    csv_path = output_dir / "final_metrics.csv"
    json_path = output_dir / "final_metrics.json"
    all_metrics.to_csv(csv_path, index=False)
    all_metrics.to_json(json_path, orient="records", indent=2)
    print(f"Saved combined final metrics: {csv_path}")
    print(f"Saved combined final metrics: {json_path}")


if __name__ == "__main__":
    main()
