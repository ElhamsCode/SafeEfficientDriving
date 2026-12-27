"""Inspect highway-v0 spaces/semantics and evaluate a RandomAgent baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.random_agent import RandomAgent
from src.envs import ACTION_NAMES, make_highway_env
from src.utils.logger import save_json
from src.utils.seeding import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect HighwayEnv and run random baseline.")
    parser.add_argument("--episodes", type=int, default=20, help="Number of baseline episodes.")
    parser.add_argument("--density", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--reward-mode", type=str, default="default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "random_baseline.json",
    )
    args = parser.parse_args()

    set_global_seed(args.seed)
    env = make_highway_env(density=args.density, reward_mode=args.reward_mode, seed=args.seed)

    print("=== HighwayEnv Inspection ===")
    print(f"Observation space: {env.observation_space} (flattened from {env.env.observation_space.shape})")
    print(f"Action space:      {env.action_space}")
    print(f"Action semantics:  {ACTION_NAMES}")
    print(f"Density preset:    {args.density} (vehicles_density={env.unwrapped.config['vehicles_density']})")
    print(f"Episode duration:  {env.unwrapped.config['duration']}s")

    agent = RandomAgent(action_dim=env.action_space.n, seed=args.seed)
    metrics_list = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            action = agent.select_action(obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        metrics_list.append(info["episode_metrics"])

    env.close()

    summary = {
        "agent": "random",
        "density": args.density,
        "reward_mode": args.reward_mode,
        "episodes": args.episodes,
    }
    for key in metrics_list[0]:
        vals = [m[key] for m in metrics_list]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))

    save_json(summary, args.output)
    print("\n=== Random Baseline Summary ===")
    print(f"Mean Reward:         {summary['total_reward_mean']:.3f} +/- {summary['total_reward_std']:.3f}")
    print(f"Mean Speed (m/s):    {summary['mean_speed_mean']:.2f}")
    print(f"Completion Rate:     {summary['completed_mean'] * 100:.1f}%")
    print(f"Collision Rate:      {summary['crashed_mean'] * 100:.1f}%")
    print(f"Near-Collisions/ep:  {summary['near_collisions_mean']:.2f}")
    print(f"Saved summary to:    {args.output}")


if __name__ == "__main__":
    main()
