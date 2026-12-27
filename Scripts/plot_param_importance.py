"""Plot Optuna hyperparameter importances for multi-objective DDQN/PPO studies."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import optuna

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "hyperparameter_sensitivity"


def plot_study_importance(study: optuna.study.Study, output_path: Path) -> Path:
    """Plot fANOVA hyperparameter importances for both objectives of a study."""
    objectives = [
        ("Objective 0: Collision Rate (minimize)", 0),
        ("Objective 1: Mean Distance (maximize)", 1),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (title, idx) in zip(axes, objectives):
        importances: Dict[str, float] = optuna.importance.get_param_importances(
            study, target=lambda t, i=idx: float(t.values[i])
        )
        # Sort ascending so highest importance appears at the top of barh
        items = sorted(importances.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        vals = [float(v) for _, v in items]

        bars = ax.barh(names, vals, color="#2b6cb0" if idx == 0 else "#2f855a", alpha=0.85)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("fANOVA Importance")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)

        for bar, val in zip(bars, vals):
            ax.text(
                min(val + 0.02, 0.98),
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left" if val < 0.85 else "right",
                fontsize=9,
            )

    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    fig.suptitle(
        f"Hyperparameter Importance: {study.study_name} ({completed} completed trials)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Optuna hyperparameter importances.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["ddqn", "ppo"],
        default=["ddqn", "ppo"],
    )
    args = parser.parse_args()

    db_path = (args.results_dir / "optuna_studies.sqlite3").resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Optuna database not found: {db_path}")

    storage = f"sqlite:///{db_path.as_posix()}"
    existing_names = {s.study_name for s in optuna.get_all_study_summaries(storage)}

    for algo in args.algorithms:
        study_name = f"{algo}_safety_medium"
        if study_name not in existing_names:
            print(f"Skipping {study_name}: not found in {db_path}")
            continue
        study = optuna.load_study(study_name=study_name, storage=storage)
        completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        if completed < 2:
            print(f"Skipping {study_name}: need at least 2 completed trials (has {completed}).")
            continue

        out_path = args.results_dir / algo / "param_importance.png"
        plot_study_importance(study, out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
