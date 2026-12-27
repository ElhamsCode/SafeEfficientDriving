"""Train and compare policies across training and evaluation traffic densities."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import DDQNAgent, PPOAgent
from src.envs import make_highway_env
from src.utils.seeding import set_global_seed


DENSITIES = ("low", "medium", "high")
TRAINING_DENSITIES = ("low", "high")
POLICIES = (
    ("ddqn", "default"),
    ("ddqn", "efficiency"),
    ("ddqn", "safety"),
    ("ddqn", "traffic_flow"),
    ("ppo", "default"),
    ("ppo", "traffic_flow"),
)
METRICS = (
    ("collision_rate", "Collision rate"),
    ("completion_rate", "Completion rate"),
    ("mean_distance", "Mean distance per episode (m)"),
    ("mean_speed", "Mean speed (m/s)"),
    ("mean_near_collisions", "Near-collision steps per episode"),
    ("mean_hard_brakes", "Hard-braking events per episode"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def archive_partial_run(run_dir: Path, archive_root: Path, run_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S_%f")
    archive_dir = archive_root / f"{run_name}_partial_{timestamp}"
    archive_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(archive_dir))
    return archive_dir


def training_jobs(
    ddqn_seeds: Sequence[int],
    ppo_seeds: Sequence[int],
    densities: Sequence[str] = TRAINING_DENSITIES,
) -> List[Tuple[str, str, str, int]]:
    return [
        (algo, reward_mode, density, seed)
        for algo, reward_mode in POLICIES
        for density in densities
        for seed in (ddqn_seeds if algo == "ddqn" else ppo_seeds)
    ]


def canonical_path(path: str | Path) -> str:
    return str(Path(path).resolve()).casefold()


def cached_medium_row(
    cache: pd.DataFrame,
    checkpoint: Path,
    algo: str,
    reward_mode: str,
    training_seed: int,
    episodes: int,
    evaluation_seed: int,
) -> Optional[Dict[str, Any]]:
    required_columns = {
        "training_seed",
        "training_density",
        "evaluation_seed",
        "checkpoint",
        "algo",
        "reward_mode",
        "density",
        "episodes",
    }
    if not required_columns.issubset(cache.columns):
        return None

    rows = cache.loc[
        (cache["algo"] == algo)
        & (cache["reward_mode"] == reward_mode)
        & (cache["training_seed"] == training_seed)
        & (cache["training_density"] == "medium")
        & (cache["evaluation_seed"] == evaluation_seed)
        & (cache["density"] == "medium")
        & (cache["episodes"] == episodes)
    ]
    for _, row in rows.iterrows():
        if canonical_path(row["checkpoint"]) == canonical_path(checkpoint):
            return row.to_dict()
    return None


def run_config_matches(
    config: Dict[str, Any],
    algo: str,
    reward_mode: str,
    density: str,
    seed: int,
    total_steps: int,
) -> bool:
    if (
        config.get("algo") != algo
        or config.get("reward_mode") != reward_mode
        or config.get("density") != density
        or config.get("seed") != seed
        or config.get("total_steps") != total_steps
    ):
        return False
    if algo == "ddqn":
        return config.get("hyperparameters", {}).get("eps_decay_steps") == 5_000
    return True


def run_training(args: argparse.Namespace, output_root: Path) -> None:
    training_root = output_root / "training"
    training_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "training_manifest.json"
    manifest: Dict[str, Any] = {
        "created_at": utc_now(),
        "training": {
            "total_steps": args.total_steps,
            "eval_freq": args.eval_freq,
            "eval_episodes": args.train_eval_episodes,
            "seeds": {
                "ddqn": args.training_seeds,
                "ppo": args.ppo_training_seeds,
            },
            "densities": list(TRAINING_DENSITIES),
            "policies": [{"algo": a, "reward_mode": r} for a, r in POLICIES],
        },
        "runs": [],
        "attempt_history": [],
    }
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["runs"] = prior.get("runs", [])
        manifest["attempt_history"] = prior.get("attempt_history", [])
        manifest["created_at"] = prior.get("created_at", manifest["created_at"])

    train_script = PROJECT_ROOT / "Scripts" / "train.py"
    for algo, reward_mode, density, seed in training_jobs(
        args.training_seeds, args.ppo_training_seeds, TRAINING_DENSITIES
    ):
        run_name = f"{algo}_{reward_mode}_{density}_seed{seed}"
        previous_records = [
            record for record in manifest["runs"] if record.get("run") == run_name
        ]
        manifest["runs"] = [
            record for record in manifest["runs"] if record.get("run") != run_name
        ]
        manifest["attempt_history"].extend(previous_records)
        run_dir = training_root / run_name
        config_path = run_dir / "config.json"
        checkpoint = run_dir / "final_model.pt"

        if run_dir.exists():
            if config_path.is_file() and checkpoint.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if run_config_matches(
                    config, algo, reward_mode, density, seed, args.total_steps
                ):
                    record = {
                        "run": run_name,
                        "status": "skipped_existing_complete",
                        "checkpoint": str(checkpoint.resolve()),
                        "checkpoint_sha256": sha256_file(checkpoint),
                        "config_sha256": sha256_file(config_path),
                    }
                    manifest["runs"].append(record)
                    write_json(manifest_path, manifest)
                    continue
            if config_path.is_file() and not checkpoint.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if run_config_matches(
                    config, algo, reward_mode, density, seed, args.total_steps
                ):
                    archive_dir = archive_partial_run(
                        run_dir, output_root / "incomplete_runs", run_name
                    )
                    manifest["attempt_history"].append(
                        {
                            "run": run_name,
                            "status": "partial_archived_for_restart",
                            "archived_path": str(archive_dir.resolve()),
                            "archived_at": utc_now(),
                        }
                    )
                else:
                    raise FileExistsError(
                        f"Run config does not match the study design: {config_path}"
                    )
            else:
                raise FileExistsError(
                    f"Refusing to overwrite incomplete or mismatched run: {run_dir}"
                )

        command = [
            sys.executable,
            str(train_script),
            "--algo",
            algo,
            "--reward-mode",
            reward_mode,
            "--density",
            density,
            "--total-steps",
            str(args.total_steps),
            "--eval-freq",
            str(args.eval_freq),
            "--eval-episodes",
            str(args.train_eval_episodes),
            "--seed",
            str(seed),
            "--output-dir",
            str(training_root),
        ]
        if algo == "ddqn":
            command.extend(["--eps-decay-steps", "5000"])

        record = {
            "run": run_name,
            "status": "running",
            "started_at": utc_now(),
            "command": command,
            "working_directory": str(PROJECT_ROOT),
        }
        manifest["runs"].append(record)
        write_json(manifest_path, manifest)

        print(f"\n=== Training {run_name} ===", flush=True)
        started = time.perf_counter()
        result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        record["duration_seconds"] = time.perf_counter() - started
        record["completed_at"] = utc_now()
        record["return_code"] = result.returncode
        if result.returncode != 0:
            record["status"] = "failed"
            write_json(manifest_path, manifest)
            raise subprocess.CalledProcessError(result.returncode, command)
        if not checkpoint.is_file() or not config_path.is_file():
            record["status"] = "failed_missing_outputs"
            write_json(manifest_path, manifest)
            raise FileNotFoundError(f"Training did not produce expected files for {run_name}")

        record.update(
            {
                "status": "completed",
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256_file(checkpoint),
                "config_sha256": sha256_file(config_path),
            }
        )
        write_json(manifest_path, manifest)


def discover_checkpoints(
    run_roots: Sequence[Path],
    training_densities: Sequence[str],
    seeds_by_algo: Dict[str, Sequence[int]],
    total_steps: int,
) -> List[Dict[str, Any]]:
    checkpoints: List[Dict[str, Any]] = []
    missing: List[str] = []
    for algo, reward_mode in POLICIES:
        for density in training_densities:
            for seed in seeds_by_algo[algo]:
                run_name = f"{algo}_{reward_mode}_{density}_seed{seed}"
                candidates = [root / run_name for root in run_roots]
                complete = [
                    path
                    for path in candidates
                    if (path / "config.json").is_file()
                    and (path / "final_model.pt").is_file()
                ]
                if not complete:
                    missing.append(run_name)
                    continue
                if len(complete) > 1:
                    raise ValueError(
                        f"Multiple complete result folders found for {run_name}: "
                        + ", ".join(str(path) for path in complete)
                    )

                run_dir = complete[0]
                config_path = run_dir / "config.json"
                checkpoint = run_dir / "final_model.pt"
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not run_config_matches(
                    config, algo, reward_mode, density, seed, total_steps
                ):
                    raise ValueError(f"Run config does not match the study design: {config_path}")
                checkpoints.append(
                    {
                        "algo": algo,
                        "reward_mode": reward_mode,
                        "training_density": density,
                        "training_seed": seed,
                        "training_steps": config["total_steps"],
                        "run_dir": run_dir.resolve(),
                        "config_path": config_path.resolve(),
                        "checkpoint": checkpoint.resolve(),
                        "config": config,
                    }
                )
    if missing:
        raise FileNotFoundError(
            "Missing completed training runs: " + ", ".join(missing)
        )
    return checkpoints


def load_agent(algo: str, checkpoint: Path, obs_dim: int, action_dim: int):
    if algo == "ddqn":
        agent = DDQNAgent(obs_dim, action_dim)
    else:
        agent = PPOAgent(obs_dim, action_dim)
    agent.load(checkpoint)
    return agent


def evaluate_checkpoint(
    model: Dict[str, Any],
    densities: Sequence[str],
    episodes: int,
    eval_seed: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    set_global_seed(eval_seed)

    probe = make_highway_env(
        density=densities[0], reward_mode=model["reward_mode"]
    )
    obs_dim = int(probe.observation_space.shape[0])
    action_dim = int(probe.action_space.n)
    probe.close()
    agent = load_agent(model["algo"], model["checkpoint"], obs_dim, action_dim)

    for density in densities:
        env = make_highway_env(density=density, reward_mode=model["reward_mode"])
        episode_metrics: List[Dict[str, float]] = []
        inference_times: List[float] = []
        for episode in range(episodes):
            obs, _ = env.reset(seed=eval_seed + episode)
            done = False
            while not done:
                started = time.perf_counter()
                action = agent.select_action(obs, deterministic=True)
                inference_times.append((time.perf_counter() - started) * 1000.0)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            episode_metrics.append(info["episode_metrics"])
        env.close()

        rows.append(
            {
                "algo": model["algo"],
                "reward_mode": model["reward_mode"],
                "training_density": model["training_density"],
                "evaluation_density": density,
                "training_seed": model["training_seed"],
                "training_steps": model["training_steps"],
                "episodes": episodes,
                "evaluation_seed": eval_seed,
                "episode_seed_end": eval_seed + episodes - 1,
                "checkpoint": str(model["checkpoint"]),
                "checkpoint_sha256": sha256_file(model["checkpoint"]),
                "config": str(model["config_path"]),
                "config_sha256": sha256_file(model["config_path"]),
                "mean_reward": float(np.mean([m["total_reward"] for m in episode_metrics])),
                "std_reward": float(np.std([m["total_reward"] for m in episode_metrics])),
                "mean_raw_reward": float(np.mean([m["raw_env_reward"] for m in episode_metrics])),
                "mean_speed": float(np.mean([m["mean_speed"] for m in episode_metrics])),
                "mean_distance": float(np.mean([m["total_distance"] for m in episode_metrics])),
                "completion_rate": float(np.mean([m["completed"] for m in episode_metrics])),
                "collision_rate": float(np.mean([m["crashed"] for m in episode_metrics])),
                "collision_free_rate": 1.0
                - float(np.mean([m["crashed"] for m in episode_metrics])),
                "offroad_rate": float(np.mean([m.get("offroad", 0.0) for m in episode_metrics])),
                "timeout_rate": float(
                    np.mean([m.get("timed_out", 0.0) for m in episode_metrics])
                ),
                "mean_lane_changes": float(
                    np.mean([m["lane_changes"] for m in episode_metrics])
                ),
                "mean_hard_brakes": float(
                    np.mean([m["hard_brakes"] for m in episode_metrics])
                ),
                "mean_near_collisions": float(
                    np.mean([m["near_collisions"] for m in episode_metrics])
                ),
                "inference_ms_per_step": float(np.mean(inference_times)),
                "evaluation_source": "fresh",
            }
        )
        current = rows[-1]
        print(
            f"[{model['algo']} {model['reward_mode']} trained={model['training_density']} "
            f"seed={model['training_seed']} tested={density}] "
            f"crash={current['collision_rate']:.2f} "
            f"complete={current['completion_rate']:.2f}",
            flush=True,
        )
    return rows


def cached_result(
    cache: pd.DataFrame,
    model: Dict[str, Any],
    episodes: int,
    eval_seed: int,
) -> Optional[Dict[str, Any]]:
    cached = cached_medium_row(
        cache,
        model["checkpoint"],
        model["algo"],
        model["reward_mode"],
        model["training_seed"],
        episodes,
        eval_seed,
    )
    if cached is None:
        return None
    row = cached
    row["evaluation_density"] = row.pop("density")
    row.update(
        {
            "training_steps": model["training_steps"],
            "episode_seed_end": eval_seed + episodes - 1,
            "checkpoint": str(model["checkpoint"]),
            "checkpoint_sha256": sha256_file(model["checkpoint"]),
            "config": str(model["config_path"]),
            "config_sha256": sha256_file(model["config_path"]),
            "evaluation_source": "reused_existing_final_metrics",
        }
    )
    return row


def plot_matrices(data: pd.DataFrame, output_dir: Path) -> List[str]:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_files: List[str] = []
    panels = [(algo, reward) for algo, reward in POLICIES]

    for metric, label in METRICS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
        for index, (algo, reward_mode) in enumerate(panels):
            ax = axes.flat[index]
            selected = data.loc[
                (data["algo"] == algo) & (data["reward_mode"] == reward_mode)
            ]
            matrix = np.full((len(DENSITIES), len(DENSITIES)), np.nan)
            for row_idx, training_density in enumerate(DENSITIES):
                for col_idx, evaluation_density in enumerate(DENSITIES):
                    values = selected.loc[
                        (selected["training_density"] == training_density)
                        & (selected["evaluation_density"] == evaluation_density),
                        metric,
                    ].dropna()
                    if not values.empty:
                        matrix[row_idx, col_idx] = float(values.mean())
            image = ax.imshow(matrix, aspect="auto", cmap="viridis")
            ax.set_title(f"{algo.upper()} — {reward_mode}")
            ax.set_xticks(range(len(DENSITIES)), DENSITIES)
            ax.set_yticks(range(len(DENSITIES)), DENSITIES)
            ax.set_xlabel("Evaluation density")
            ax.set_ylabel("Training density")
            for row_idx in range(len(DENSITIES)):
                for col_idx in range(len(DENSITIES)):
                    value = matrix[row_idx, col_idx]
                    if np.isfinite(value):
                        ax.text(
                            col_idx,
                            row_idx,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            color="white" if value < np.nanmean(matrix) else "black",
                            fontsize=9,
                        )
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(f"Density generalization: {label} (mean across training seeds)")
        fig.tight_layout()
        path = plots_dir / f"density_matrix_{metric}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plot_files.append(str(path.resolve()))
        print(f"Saved plot: {path}")
    return plot_files


def evaluate_all(
    args: argparse.Namespace,
    output_root: Path,
    run_roots: Sequence[Path],
) -> None:
    models = discover_checkpoints(
        run_roots,
        DENSITIES,
        {
            "ddqn": args.training_seeds,
            "ppo": args.ppo_training_seeds,
        },
        args.total_steps,
    )
    cache_path = args.medium_cache.resolve()
    cache = pd.read_csv(cache_path) if cache_path.is_file() else pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    output_root.mkdir(parents=True, exist_ok=True)

    for model in models:
        for density in DENSITIES:
            cached = None
            if density == "medium" and args.reuse_medium_cache:
                cached = cached_result(cache, model, args.episodes, args.eval_seed)
            if cached is not None:
                rows.append(cached)
                print(
                    f"[{model['algo']} {model['reward_mode']} trained=medium "
                    f"seed={model['training_seed']} tested=medium] reused existing evaluation",
                    flush=True,
                )
                continue
            rows.extend(
                evaluate_checkpoint(
                    model, [density], args.episodes, args.eval_seed
                )
            )
        pd.DataFrame(rows).to_csv(
            output_root / "density_generalization_metrics.csv", index=False
        )

    data = pd.DataFrame(rows)
    csv_path = output_root / "density_generalization_metrics.csv"
    json_path = output_root / "density_generalization_metrics.json"
    data.to_csv(csv_path, index=False)
    data.to_json(json_path, orient="records", indent=2)
    plots = plot_matrices(data, output_root)
    manifest = {
        "created_at": utc_now(),
        "script": str(Path(__file__).resolve()),
        "evaluation": {
            "episodes_per_cell": args.episodes,
            "episode_seeds": list(range(args.eval_seed, args.eval_seed + args.episodes)),
            "evaluation_densities": list(DENSITIES),
            "training_seeds": {
                "ddqn": args.training_seeds,
                "ppo": args.ppo_training_seeds,
            },
            "training_densities": list(DENSITIES),
            "policies": [{"algo": a, "reward_mode": r} for a, r in POLICIES],
        },
        "run_roots": [str(path.resolve()) for path in run_roots],
        "medium_cache": {
            "path": str(cache_path),
            "sha256": sha256_file(cache_path) if cache_path.is_file() else None,
        },
        "models": [
            {
                "algo": model["algo"],
                "reward_mode": model["reward_mode"],
                "training_density": model["training_density"],
                "training_seed": model["training_seed"],
                "checkpoint": str(model["checkpoint"]),
                "checkpoint_sha256": sha256_file(model["checkpoint"]),
                "config": str(model["config_path"]),
                "config_sha256": sha256_file(model["config_path"]),
            }
            for model in models
        ],
        "outputs": {
            "csv": str(csv_path.resolve()),
            "json": str(json_path.resolve()),
            "plots": plots,
        },
    }
    write_json(output_root / "density_generalization_manifest.json", manifest)
    print(f"Saved metrics: {csv_path}")
    print(f"Saved manifest: {output_root / 'density_generalization_manifest.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train selected policies and compare density generalization."
    )
    parser.add_argument(
        "--mode",
        choices=("train", "evaluate", "all"),
        default="all",
        help="Train low/high runs, evaluate completed checkpoints, or do both.",
    )
    parser.add_argument(
        "--run-roots",
        nargs="+",
        type=Path,
        default=None,
        help="Directories containing standard named training run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "density_generalization",
    )
    parser.add_argument("--training-seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--ppo-training-seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Training seeds for PPO runs; defaults to seed 0.",
    )
    parser.add_argument("--total-steps", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=2_000)
    parser.add_argument("--train-eval-episodes", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=50_000)
    parser.add_argument(
        "--medium-cache",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "custom_comparison"
        / "final_evaluations"
        / "final_comparison"
        / "final_metrics.csv",
    )
    parser.add_argument(
        "--no-reuse-medium-cache",
        action="store_true",
        help="Re-evaluate medium checkpoints instead of reusing matching held-out metrics.",
    )
    args = parser.parse_args()
    if args.total_steps < 1 or args.eval_freq < 1:
        parser.error("--total-steps and --eval-freq must be positive")
    if args.episodes < 1 or args.train_eval_episodes < 1:
        parser.error("episode counts must be positive")
    if not args.training_seeds:
        parser.error("provide at least one DDQN training seed")
    if not args.ppo_training_seeds:
        parser.error("provide at least one PPO training seed")
    args.reuse_medium_cache = not args.no_reuse_medium_cache
    return args


def main() -> None:
    args = parse_args()
    output_root = args.output_dir.resolve()
    training_root = output_root / "training"
    if args.mode in ("train", "all"):
        run_training(args, output_root)
    if args.mode in ("evaluate", "all"):
        if args.run_roots is None:
            run_roots = [
                PROJECT_ROOT / "results" / "comparison",
                PROJECT_ROOT / "results" / "custom_comparison",
                training_root,
            ]
        else:
            run_roots = [path.resolve() for path in args.run_roots]
            if training_root not in run_roots:
                run_roots.append(training_root)
        evaluate_all(args, output_root, run_roots)


if __name__ == "__main__":
    main()
