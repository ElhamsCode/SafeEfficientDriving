"""Unified training script for Double DQN and PPO on HighwayEnv."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import DDQNAgent, DDQNConfig, PPOAgent, PPOConfig
from src.envs import REWARD_MODES, make_highway_env
from src.utils.logger import CSVLogger, save_json
from src.utils.seeding import set_global_seed


def evaluate_policy(
    agent: DDQNAgent | PPOAgent,
    density: str,
    reward_mode: str,
    num_episodes: int,
    eval_seed_base: int = 10_000,
) -> Dict[str, float]:
    """Evaluate agent deterministically on separate held-out episodes."""
    eval_env = make_highway_env(density=density, reward_mode=reward_mode)
    ep_metrics: List[Dict[str, float]] = []

    for i in range(num_episodes):
        obs, _ = eval_env.reset(seed=eval_seed_base + i)
        done = False
        while not done:
            action = agent.select_action(obs, deterministic=True)
            obs, _, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        ep_metrics.append(info["episode_metrics"])

    eval_env.close()

    return {
        "mean_reward": float(np.mean([m["total_reward"] for m in ep_metrics])),
        "std_reward": float(np.std([m["total_reward"] for m in ep_metrics])),
        "mean_raw_reward": float(np.mean([m["raw_env_reward"] for m in ep_metrics])),
        "mean_speed": float(np.mean([m["mean_speed"] for m in ep_metrics])),
        "mean_distance": float(np.mean([m["total_distance"] for m in ep_metrics])),
        "completion_rate": float(np.mean([m["completed"] for m in ep_metrics])),
        "collision_rate": float(np.mean([m["crashed"] for m in ep_metrics])),
        "offroad_rate": float(np.mean([m.get("offroad", 0.0) for m in ep_metrics])),
        "timeout_rate": float(np.mean([m.get("timed_out", 0.0) for m in ep_metrics])),
        "mean_lane_changes": float(np.mean([m["lane_changes"] for m in ep_metrics])),
        "mean_hard_brakes": float(np.mean([m["hard_brakes"] for m in ep_metrics])),
        "mean_near_collisions": float(np.mean([m["near_collisions"] for m in ep_metrics])),
    }


def train_ddqn(args: argparse.Namespace, run_dir: Path) -> None:
    env = make_highway_env(density=args.density, reward_mode=args.reward_mode, seed=args.seed)
    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)

    cfg = DDQNConfig(
        lr=args.lr if args.lr is not None else DDQNConfig.lr,
        gamma=args.gamma,
        eps_decay_steps=args.eps_decay_steps,
    )
    agent = DDQNAgent(obs_dim, action_dim, config=cfg)

    save_json(
        {
            "algo": "ddqn",
            "density": args.density,
            "reward_mode": args.reward_mode,
            "seed": args.seed,
            "total_steps": args.total_steps,
            "hyperparameters": asdict(cfg),
        },
        run_dir / "config.json",
    )

    train_logger = CSVLogger(run_dir / "train_episodes.csv")
    eval_logger = CSVLogger(run_dir / "eval_metrics.csv")

    best_eval_reward = -float("inf")
    start_time = time.perf_counter()

    obs, _ = env.reset(seed=args.seed)
    ep_idx = 0
    next_eval_step = args.eval_freq

    for step in range(1, args.total_steps + 1):
        action = agent.select_action(obs, deterministic=False)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        agent.store_transition(obs, action, reward, next_obs, done)
        agent.update()
        obs = next_obs

        if done:
            ep_idx += 1
            m = info["episode_metrics"]
            train_logger.log({"step": step, "episode": ep_idx, **m})
            obs, _ = env.reset(seed=args.seed + ep_idx)

        if step >= next_eval_step or step == args.total_steps:
            eval_stats = evaluate_policy(
                agent, args.density, args.reward_mode, args.eval_episodes
            )
            elapsed = time.perf_counter() - start_time
            eval_logger.log({"step": step, "wall_time_sec": elapsed, **eval_stats})
            print(
                f"[DDQN | step {step}/{args.total_steps}] "
                f"eval_rew={eval_stats['mean_reward']:.2f} "
                f"speed={eval_stats['mean_speed']:.1f} "
                f"crash={eval_stats['collision_rate']*100:.1f}%"
            )
            if eval_stats["mean_reward"] > best_eval_reward:
                best_eval_reward = eval_stats["mean_reward"]
                agent.save(run_dir / "best_model.pt")
            next_eval_step += args.eval_freq

    agent.save(run_dir / "final_model.pt")
    env.close()


def train_ppo(args: argparse.Namespace, run_dir: Path) -> None:
    env = make_highway_env(density=args.density, reward_mode=args.reward_mode, seed=args.seed)
    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)

    cfg = PPOConfig(
        lr=args.lr if args.lr is not None else PPOConfig.lr,
        gamma=args.gamma,
        clip_eps=args.clip_eps,
        rollout_steps=args.rollout_steps,
    )
    agent = PPOAgent(obs_dim, action_dim, config=cfg)

    save_json(
        {
            "algo": "ppo",
            "density": args.density,
            "reward_mode": args.reward_mode,
            "seed": args.seed,
            "total_steps": args.total_steps,
            "hyperparameters": asdict(cfg),
        },
        run_dir / "config.json",
    )

    train_logger = CSVLogger(run_dir / "train_episodes.csv")
    eval_logger = CSVLogger(run_dir / "eval_metrics.csv")

    best_eval_reward = -float("inf")
    start_time = time.perf_counter()

    obs, _ = env.reset(seed=args.seed)
    ep_idx = 0
    step = 0
    next_eval_step = args.eval_freq

    while step < args.total_steps:
        last_done = False
        for _ in range(cfg.rollout_steps):
            action, log_prob, value = agent.select_action_with_value(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store_step(obs, action, log_prob, reward, done, value)

            step += 1
            obs = next_obs
            last_done = done

            if done:
                ep_idx += 1
                m = info["episode_metrics"]
                train_logger.log({"step": step, "episode": ep_idx, **m})
                obs, _ = env.reset(seed=args.seed + ep_idx)

            if step >= args.total_steps:
                break

        agent.update(obs, last_done)

        if step >= next_eval_step or step >= args.total_steps:
            eval_stats = evaluate_policy(
                agent, args.density, args.reward_mode, args.eval_episodes
            )
            elapsed = time.perf_counter() - start_time
            eval_logger.log({"step": step, "wall_time_sec": elapsed, **eval_stats})
            print(
                f"[PPO  | step {step}/{args.total_steps}] "
                f"eval_rew={eval_stats['mean_reward']:.2f} "
                f"speed={eval_stats['mean_speed']:.1f} "
                f"crash={eval_stats['collision_rate']*100:.1f}%"
            )
            if eval_stats["mean_reward"] > best_eval_reward:
                best_eval_reward = eval_stats["mean_reward"]
                agent.save(run_dir / "best_model.pt")
            while next_eval_step <= step:
                next_eval_step += args.eval_freq

    agent.save(run_dir / "final_model.pt")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DDQN or PPO on HighwayEnv.")
    parser.add_argument("--algo", type=str, required=True, choices=["ddqn", "ppo"])
    parser.add_argument("--reward-mode", type=str, default="default", choices=list(REWARD_MODES))
    parser.add_argument("--density", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--total-steps", type=int, default=40_000)
    parser.add_argument("--eval-freq", type=int, default=4_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)

    # Optional hyperparameter overrides
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps-decay-steps", type=int, default=20_000)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()

    set_global_seed(args.seed)
    run_name = f"{args.algo}_{args.reward_mode}_{args.density}_seed{args.seed}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.algo == "ddqn":
        train_ddqn(args, run_dir)
    else:
        train_ppo(args, run_dir)


if __name__ == "__main__":
    main()
