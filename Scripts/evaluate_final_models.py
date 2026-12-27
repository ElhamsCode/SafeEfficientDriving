"""Evaluate final checkpoints for multiple training seeds on held-out episodes."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATE_SCRIPT = PROJECT_ROOT / "Scripts" / "evaluate.py"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate final_model.pt checkpoints and combine their metrics."
    )
    parser.add_argument("--algo", required=True, choices=["ddqn", "ppo"])
    parser.add_argument(
        "--reward-mode",
        required=True,
        choices=["default", "efficiency", "traffic_flow", "safety", "balanced"],
    )
    parser.add_argument("--training-density", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--training-seeds", nargs="+", type=int, required=True)
    parser.add_argument(
        "--densities",
        nargs="+",
        default=["medium"],
        choices=["low", "medium", "high"],
        help="Evaluation densities; use unseen densities to measure generalization.",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=50_000)
    parser.add_argument("--run-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to <run-root>/final_evaluations/<algo>_<reward-mode>.",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    run_root = args.run_root.resolve()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = run_root / "final_evaluations" / f"{args.algo}_{args.reward_mode}"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []
    for training_seed in args.training_seeds:
        run_name = (
            f"{args.algo}_{args.reward_mode}_{args.training_density}"
            f"_seed{training_seed}"
        )
        checkpoint = run_root / run_name / "final_model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Final model checkpoint not found: {checkpoint}")

        seed_output_dir = output_dir / f"training_seed_{training_seed}"
        command = [
            sys.executable,
            str(EVALUATE_SCRIPT),
            "--algo",
            args.algo,
            "--checkpoint",
            str(checkpoint),
            "--reward-mode",
            args.reward_mode,
            "--densities",
            *args.densities,
            "--episodes",
            str(args.episodes),
            "--seed",
            str(args.eval_seed),
            "--output-dir",
            str(seed_output_dir),
        ]
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

        metrics_path = seed_output_dir / f"eval_{args.algo}_{args.reward_mode}.csv"
        metrics = pd.read_csv(metrics_path)
        metrics.insert(0, "training_seed", training_seed)
        metrics.insert(1, "training_density", args.training_density)
        metrics.insert(2, "evaluation_seed", args.eval_seed)
        metrics.insert(3, "checkpoint", str(checkpoint))
        seed_results.append(metrics)

    final_metrics = pd.concat(seed_results, ignore_index=True)
    csv_path = output_dir / "final_metrics.csv"
    json_path = output_dir / "final_metrics.json"
    final_metrics.to_csv(csv_path, index=False)
    final_metrics.to_json(json_path, orient="records", indent=2)
    print(f"Saved final-model metrics: {csv_path}")
    print(f"Saved final-model metrics: {json_path}")


if __name__ == "__main__":
    main()
