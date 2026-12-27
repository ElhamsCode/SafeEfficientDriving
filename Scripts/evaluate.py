"""Evaluate trained DDQN/PPO checkpoints or Random baseline across traffic densities."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import DDQNAgent, PPOAgent, RandomAgent
from src.envs import REWARD_MODES, make_highway_env
from src.utils.logger import save_json
from src.utils.seeding import set_global_seed
from src.utils.video import save_gif


def load_agent(algo: str, checkpoint: Path | None, obs_dim: int, action_dim: int, seed: int):
    if algo == "random":
        return RandomAgent(action_dim=action_dim, seed=seed)
    if checkpoint is None:
        raise ValueError(f"--checkpoint is required for algo '{algo}'.")
    if algo == "ddqn":
        agent = DDQNAgent(obs_dim, action_dim)
        agent.load(checkpoint)
        return agent
    if algo == "ppo":
        agent = PPOAgent(obs_dim, action_dim)
        agent.load(checkpoint)
        return agent
    raise ValueError(f"Unknown algo: {algo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy across traffic densities.")
    parser.add_argument("--algo", type=str, required=True, choices=["random", "ddqn", "ppo"])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--reward-mode", type=str, default="default", choices=list(REWARD_MODES))
    parser.add_argument(
        "--densities",
        nargs="+",
        default=["low", "medium", "high"],
        choices=["low", "medium", "high"],
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--save-gif", action="store_true", help="Save GIF of the first episode per density.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "eval")
    args = parser.parse_args()

    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    probe_env = make_highway_env(density=args.densities[0], reward_mode=args.reward_mode)
    obs_dim = int(probe_env.observation_space.shape[0])
    action_dim = int(probe_env.action_space.n)
    probe_env.close()

    agent = load_agent(args.algo, args.checkpoint, obs_dim, action_dim, args.seed)
    all_rows: List[Dict[str, float | str]] = []

    for density in args.densities:
        render_mode = "rgb_array" if args.save_gif else None
        env = make_highway_env(
            density=density, reward_mode=args.reward_mode, render_mode=render_mode
        )
        ep_metrics: List[Dict[str, float]] = []
        inference_times: List[float] = []
        frames: List[np.ndarray] = []

        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done = False
            while not done:
                t0 = time.perf_counter()
                action = agent.select_action(obs, deterministic=True)
                inference_times.append((time.perf_counter() - t0) * 1000.0)

                if args.save_gif and ep == 0:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)

                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            ep_metrics.append(info["episode_metrics"])

        env.close()

        if args.save_gif and frames:
            gif_path = args.output_dir / f"{args.algo}_{args.reward_mode}_{density}.gif"
            save_gif(frames, gif_path, fps=10)
            print(f"Saved GIF: {gif_path}")

        row: Dict[str, float | str] = {
            "algo": args.algo,
            "reward_mode": args.reward_mode,
            "density": density,
            "episodes": args.episodes,
            "mean_reward": float(np.mean([m["total_reward"] for m in ep_metrics])),
            "std_reward": float(np.std([m["total_reward"] for m in ep_metrics])),
            "mean_raw_reward": float(np.mean([m["raw_env_reward"] for m in ep_metrics])),
            "mean_speed": float(np.mean([m["mean_speed"] for m in ep_metrics])),
            "mean_distance": float(np.mean([m["total_distance"] for m in ep_metrics])),
            "completion_rate": float(np.mean([m["completed"] for m in ep_metrics])),
            "collision_rate": float(np.mean([m["crashed"] for m in ep_metrics])),
            "collision_free_rate": 1.0 - float(np.mean([m["crashed"] for m in ep_metrics])),
            "offroad_rate": float(np.mean([m.get("offroad", 0.0) for m in ep_metrics])),
            "timeout_rate": float(np.mean([m.get("timed_out", 0.0) for m in ep_metrics])),
            "mean_lane_changes": float(np.mean([m["lane_changes"] for m in ep_metrics])),
            "mean_hard_brakes": float(np.mean([m["hard_brakes"] for m in ep_metrics])),
            "mean_near_collisions": float(np.mean([m["near_collisions"] for m in ep_metrics])),
            "inference_ms_per_step": float(np.mean(inference_times)),
        }
        all_rows.append(row)
        print(
            f"[{args.algo} | {density}] rew={row['mean_reward']:.2f} "
            f"speed={row['mean_speed']:.1f} m/s "
            f"comp={row['completion_rate']*100:.1f}% "
            f"crash={row['collision_rate']*100:.1f}% "
            f"near_col={row['mean_near_collisions']:.2f}"
        )

    df = pd.DataFrame(all_rows)
    csv_path = args.output_dir / f"eval_{args.algo}_{args.reward_mode}.csv"
    df.to_csv(csv_path, index=False)
    save_json({"results": all_rows}, args.output_dir / f"eval_{args.algo}_{args.reward_mode}.json")
    print(f"Saved evaluation results to: {csv_path}")


if __name__ == "__main__":
    main()
