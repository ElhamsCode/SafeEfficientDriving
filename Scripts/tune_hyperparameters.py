"""Tune DDQN/PPO safety policies with multi-objective Optuna studies."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd

if TYPE_CHECKING:
    import optuna
    from optuna.trial import FrozenTrial, Trial
else:
    FrozenTrial = Any
    Trial = Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "hyperparameter_sensitivity"
EVAL_SEED_BASE = 10_000
REWARD_MODE = "safety"
DENSITY = "medium"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def suggest_parameters(trial: Trial, algo: str) -> Dict[str, float | int]:
    parameters: Dict[str, float | int] = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        "gamma": trial.suggest_float("gamma", 0.95, 0.999),
    }
    if algo == "ddqn":
        parameters["eps_decay_steps"] = trial.suggest_int(
            "eps_decay_steps", 2_500, 10_000, step=2_500
        )
    elif algo == "ppo":
        parameters["clip_eps"] = trial.suggest_float("clip_eps", 0.1, 0.3)
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")
    return parameters


def create_trial_dir(output_dir: Path, study_name: str, trial_number: int) -> Path:
    trial_dir = output_dir / "trials" / study_name / f"trial_{trial_number:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    return trial_dir


def build_train_command(
    algo: str,
    parameters: Dict[str, float | int],
    seed: int,
    total_steps: int,
    eval_freq: int,
    eval_episodes: int,
    output_dir: Path,
) -> List[str]:
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--algo",
        algo,
        "--reward-mode",
        REWARD_MODE,
        "--density",
        DENSITY,
        "--total-steps",
        str(total_steps),
        "--eval-freq",
        str(min(eval_freq, total_steps)),
        "--eval-episodes",
        str(eval_episodes),
        "--seed",
        str(seed),
        "--lr",
        str(parameters["lr"]),
        "--gamma",
        str(parameters["gamma"]),
        "--output-dir",
        str(output_dir),
    ]
    if algo == "ddqn":
        command.extend(["--eps-decay-steps", str(parameters["eps_decay_steps"])])
    elif algo == "ppo":
        command.extend(["--clip-eps", str(parameters["clip_eps"])])
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")
    return command


def read_final_metrics(metrics_path: Path, expected_steps: int) -> Dict[str, float]:
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Training did not create evaluation metrics: {metrics_path}")
    metrics = pd.read_csv(metrics_path)
    if metrics.empty or "step" not in metrics.columns:
        raise ValueError(f"Evaluation metrics are empty or malformed: {metrics_path}")
    final_rows = metrics.loc[metrics["step"] == expected_steps]
    if final_rows.empty:
        last_step = metrics["step"].iloc[-1]
        raise ValueError(
            f"Expected final evaluation at {expected_steps} steps, got {last_step}: "
            f"{metrics_path}"
        )
    final = final_rows.iloc[-1]
    required_metrics = ("collision_rate", "mean_distance")
    missing = [name for name in required_metrics if name not in metrics.columns]
    if missing:
        raise ValueError(f"Missing objective metrics {missing}: {metrics_path}")
    values = {name: float(final[name]) for name in required_metrics}
    if not all(pd.notna(value) for value in values.values()):
        raise ValueError(f"Objective metrics contain invalid values: {metrics_path}")
    return values


def trial_row(trial: FrozenTrial, pareto_numbers: set[int]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "trial_number": trial.number,
        "state": trial.state.name,
        "is_pareto": trial.number in pareto_numbers,
        "collision_rate": None,
        "mean_distance": None,
    }
    if trial.values is not None and len(trial.values) == 2:
        row["collision_rate"] = trial.values[0]
        row["mean_distance"] = trial.values[1]
    row.update({f"param_{key}": value for key, value in trial.params.items()})
    row.update({f"user_{key}": value for key, value in trial.user_attrs.items()})
    return row


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    if not fieldnames:
        fieldnames = ["trial_number", "state", "is_pareto", "collision_rate", "mean_distance"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_study(study: optuna.study.Study, algo: str, output_dir: Path) -> Dict[str, Any]:
    study_dir = output_dir / algo
    study_dir.mkdir(parents=True, exist_ok=True)
    pareto_trials = study.best_trials
    pareto_numbers = {trial.number for trial in pareto_trials}
    all_rows = [
        trial_row(trial, pareto_numbers)
        for trial in study.get_trials(deepcopy=True)
    ]
    pareto_rows = [row for row in all_rows if row["is_pareto"]]

    all_trials_path = study_dir / "trials.csv"
    pareto_path = study_dir / "pareto_front.csv"
    plot_path = study_dir / "pareto_front.png"
    write_csv(all_trials_path, all_rows)
    write_csv(pareto_path, pareto_rows)

    completed_rows = [
        row
        for row in all_rows
        if row["state"] == "COMPLETE"
        and row["collision_rate"] is not None
        and row["mean_distance"] is not None
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    if completed_rows:
        collisions = [float(row["collision_rate"]) for row in completed_rows]
        distances = [float(row["mean_distance"]) for row in completed_rows]
        pareto_mask = [bool(row["is_pareto"]) for row in completed_rows]
        ax.scatter(
            [value for value, is_pareto in zip(collisions, pareto_mask) if not is_pareto],
            [value for value, is_pareto in zip(distances, pareto_mask) if not is_pareto],
            label="Other completed trials",
            alpha=0.7,
        )
        ax.scatter(
            [value for value, is_pareto in zip(collisions, pareto_mask) if is_pareto],
            [value for value, is_pareto in zip(distances, pareto_mask) if is_pareto],
            label="Pareto-optimal trials",
            marker="*",
            s=150,
        )
        for row in completed_rows:
            ax.annotate(
                str(row["trial_number"]),
                (float(row["collision_rate"]), float(row["mean_distance"])),
                fontsize=8,
            )
        ax.legend()
    ax.set_xlabel("Collision rate (minimize)")
    ax.set_ylabel("Mean episode distance in meters (maximize)")
    ax.set_title(f"{algo.upper()} safety: Optuna trial outcomes")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    complete_count = sum(
        trial.state.name == "COMPLETE"
        for trial in study.get_trials(deepcopy=False)
    )
    pruned_count = sum(
        trial.state.name == "PRUNED"
        for trial in study.get_trials(deepcopy=False)
    )
    summary = {
        "algo": algo,
        "study_name": study.study_name,
        "reward_mode": REWARD_MODE,
        "density": DENSITY,
        "completed_trials": complete_count,
        "pruned_trials": pruned_count,
        "total_trials": len(study.trials),
        "pareto_trial_numbers": sorted(pareto_numbers),
        "outputs": {
            "trials_csv": str(all_trials_path.resolve()),
            "pareto_csv": str(pareto_path.resolve()),
            "pareto_plot": str(plot_path.resolve()),
        },
    }
    (study_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_train_with_pruning(
    command: List[str],
    metrics_path: Path,
    total_steps: int,
    enable_pruning: bool,
    prune_after_step: int,
    prune_max_collision: float,
    prune_patience: int,
    poll_interval_sec: float = 2.0,
) -> Dict[str, Any]:
    """Run train.py and terminate early if intermediate eval metrics trigger pruning."""
    proc = subprocess.Popen(command, cwd=PROJECT_ROOT)
    seen_steps: set[int] = set()
    best_collision: float = float("inf")
    best_distance: float = -float("inf")
    no_improve_count: int = 0

    def _terminate_proc() -> None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    try:
        while proc.poll() is None:
            if enable_pruning and metrics_path.is_file():
                try:
                    metrics = pd.read_csv(metrics_path)
                except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
                    metrics = pd.DataFrame()

                if (
                    not metrics.empty
                    and {"step", "collision_rate", "mean_distance"}.issubset(metrics.columns)
                ):
                    for _, row in metrics.iterrows():
                        step = int(row["step"])
                        if step in seen_steps:
                            continue
                        seen_steps.add(step)
                        collision_rate = float(row["collision_rate"])
                        mean_distance = float(row["mean_distance"])

                        improved = (collision_rate < best_collision - 1e-6) or (
                            collision_rate <= best_collision + 1e-6
                            and mean_distance > best_distance + 1.0
                        )
                        if improved:
                            best_collision = collision_rate
                            best_distance = mean_distance
                            no_improve_count = 0
                        elif step >= prune_after_step:
                            no_improve_count += 1

                        if step >= prune_after_step and step < total_steps:
                            reason: Optional[str] = None
                            if collision_rate >= prune_max_collision:
                                reason = (
                                    f"collision_rate={collision_rate:.3f} >= "
                                    f"{prune_max_collision:.3f} at step {step}"
                                )
                            elif prune_patience > 0 and no_improve_count >= prune_patience:
                                reason = (
                                    f"no improvement for {no_improve_count} consecutive "
                                    f"evaluations (best collision={best_collision:.3f}, "
                                    f"best distance={best_distance:.2f} m) at step {step}"
                                )

                            if reason is not None:
                                print(f"[PRUNED] {reason}", flush=True)
                                _terminate_proc()
                                return {
                                    "pruned": True,
                                    "reason": reason,
                                    "step": step,
                                    "collision_rate": collision_rate,
                                    "mean_distance": mean_distance,
                                    "return_code": proc.returncode,
                                }

            time.sleep(poll_interval_sec)
    except KeyboardInterrupt:
        _terminate_proc()
        raise

    return {"pruned": False, "return_code": proc.returncode}


def objective(
    trial: Trial,
    algo: str,
    args: argparse.Namespace,
    output_dir: Path,
) -> Tuple[float, float]:
    import optuna

    parameters = suggest_parameters(trial, algo)
    trial_dir = create_trial_dir(output_dir, trial.study.study_name, trial.number)
    command = build_train_command(
        algo,
        parameters,
        args.seed,
        args.steps,
        args.eval_freq,
        args.eval_episodes,
        trial_dir,
    )
    trial.set_user_attr("command", command)
    trial.set_user_attr("training_seed", args.seed)
    trial.set_user_attr("evaluation_seed_base", EVAL_SEED_BASE)
    trial.set_user_attr("evaluation_episodes", args.eval_episodes)
    trial.set_user_attr("trial_output_dir", str(trial_dir.resolve()))

    run_dir = trial_dir / f"{algo}_{REWARD_MODE}_{DENSITY}_seed{args.seed}"
    metrics_path = run_dir / "eval_metrics.csv"

    print(
        f"\n=== {algo.upper()} safety trial {trial.number} "
        f"parameters={parameters} ===",
        flush=True,
    )
    run_result = run_train_with_pruning(
        command=command,
        metrics_path=metrics_path,
        total_steps=args.steps,
        enable_pruning=not args.disable_pruning,
        prune_after_step=args.prune_after_step,
        prune_max_collision=args.prune_max_collision,
        prune_patience=args.prune_patience,
    )
    trial.set_user_attr("return_code", run_result["return_code"])
    trial.set_user_attr("pruned", run_result["pruned"])

    if run_result["pruned"]:
        trial.set_user_attr("prune_reason", run_result["reason"])
        trial.set_user_attr("pruned_at_step", run_result["step"])
        trial.set_user_attr("collision_rate", run_result["collision_rate"])
        trial.set_user_attr("mean_distance", run_result["mean_distance"])
        raise optuna.TrialPruned(run_result["reason"])

    if run_result["return_code"] != 0:
        raise subprocess.CalledProcessError(run_result["return_code"], command)

    metrics = read_final_metrics(metrics_path, args.steps)
    checkpoint_path = run_dir / "final_model.pt"
    config_path = run_dir / "config.json"
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Training did not save its final checkpoint/config: {run_dir}")

    trial.set_user_attr("collision_rate", metrics["collision_rate"])
    trial.set_user_attr("mean_distance", metrics["mean_distance"])
    trial.set_user_attr("checkpoint", str(checkpoint_path.resolve()))
    trial.set_user_attr("checkpoint_sha256", sha256_file(checkpoint_path))
    trial.set_user_attr("config", str(config_path.resolve()))
    trial.set_user_attr("config_sha256", sha256_file(config_path))
    print(
        f"[{algo.upper()} safety trial {trial.number}] "
        f"collision={metrics['collision_rate']:.3f} "
        f"distance={metrics['mean_distance']:.2f} m",
        flush=True,
    )
    return metrics["collision_rate"], metrics["mean_distance"]


def sqlite_url(database_path: Path) -> str:
    resolved = database_path.resolve()
    return f"sqlite:///{resolved.as_posix()}"


def run_studies(args: argparse.Namespace) -> None:
    try:
        import optuna
        from optuna.trial import TrialState
    except ImportError as exc:
        raise RuntimeError(
            "Optuna is required for tuning. Install it with "
            "'.\\Scripts\\python.exe -m pip install -r requirements-optuna.txt'."
        ) from exc

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "optuna_studies.sqlite3"
    storage = sqlite_url(database_path)
    summaries: List[Dict[str, Any]] = []

    for algo_index, algo in enumerate(args.algorithms):
        study_name = (
            args.study_name
            if args.study_name and len(args.algorithms) == 1
            else f"{algo}_{REWARD_MODE}_{DENSITY}"
        )
        sampler = optuna.samplers.TPESampler(
            seed=args.seed + algo_index,
            n_startup_trials=min(4, args.trials),
            multivariate=True,
        )
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            directions=["minimize", "maximize"],
            sampler=sampler,
            load_if_exists=True,
        )
        directions = [direction.name.lower() for direction in study.directions]
        if directions != ["minimize", "maximize"]:
            raise ValueError(
                f"Existing study {study_name} has unexpected objective directions: {directions}"
            )
        stale_trials = [
            trial
            for trial in study.get_trials(deepcopy=False)
            if trial.state == TrialState.RUNNING
        ]
        for stale_trial in stale_trials:
            study.tell(stale_trial.number, state=TrialState.FAIL)
        if stale_trials:
            print(
                f"Marked {len(stale_trials)} interrupted {algo} trial(s) as failed; "
                "their files remain in the trials directory.",
                flush=True,
            )

        remaining = max(0, args.trials - len(study.trials))
        if remaining:
            print(
                f"Starting {remaining} {algo.upper()} trial(s) "
                f"(target: {args.trials}, steps/trial: {args.steps}).",
                flush=True,
            )
            try:
                study.optimize(
                    lambda trial: objective(trial, algo, args, output_dir),
                    n_trials=remaining,
                    show_progress_bar=False,
                )
            finally:
                summaries.append(export_study(study, algo, output_dir))
        else:
            print(
                f"{algo.upper()} study already contains {len(study.trials)} "
                f"trials; exporting existing results.",
                flush=True,
            )
            summaries.append(export_study(study, algo, output_dir))

    study_summary = {
        "created_at": utc_now(),
        "reward_mode": REWARD_MODE,
        "density": DENSITY,
        "objectives": [
            {"name": "collision_rate", "direction": "minimize"},
            {"name": "mean_distance", "direction": "maximize"},
        ],
        "trials_per_algorithm": args.trials,
        "training_steps_per_trial": args.steps,
        "eval_freq": args.eval_freq,
        "pruning": {
            "enabled": not args.disable_pruning,
            "after_step": args.prune_after_step,
            "max_collision_rate": args.prune_max_collision,
            "patience": args.prune_patience,
        },
        "training_seed": args.seed,
        "evaluation_seed_base": EVAL_SEED_BASE,
        "evaluation_episodes": args.eval_episodes,
        "storage": str(database_path.resolve()),
        "studies": summaries,
    }
    summary_path = output_dir / "study_summary.json"
    summary_path.write_text(json.dumps(study_summary, indent=2), encoding="utf-8")
    print(f"\nSaved study summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run resumable Optuna multi-objective studies for DDQN/PPO safety "
            "at medium traffic density."
        )
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["ddqn", "ppo"],
        default=["ddqn", "ppo"],
    )
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--disable-pruning", action="store_true")
    parser.add_argument("--prune-after-step", type=int, default=4_000)
    parser.add_argument("--prune-max-collision", type=float, default=0.8)
    parser.add_argument("--prune-patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study-name", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.eval_freq < 1:
        parser.error("--eval-freq must be at least 1")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be at least 1")
    if args.prune_after_step < 1:
        parser.error("--prune-after-step must be at least 1")
    if not (0.0 <= args.prune_max_collision <= 1.0):
        parser.error("--prune-max-collision must be between 0.0 and 1.0")
    if args.prune_patience < 0:
        parser.error("--prune-patience must be at least 0")
    if len(args.algorithms) != len(set(args.algorithms)):
        parser.error("each algorithm may be specified only once")
    return args


def main() -> None:
    run_studies(parse_args())


if __name__ == "__main__":
    main()
