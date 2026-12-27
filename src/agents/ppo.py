"""Proximal Policy Optimization (PPO) Actor-Critic agent with GAE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .base import BaseAgent


@dataclass
class PPOConfig:
    """Hyperparameters for PPO."""

    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 1024
    update_epochs: int = 10
    minibatch_size: int = 64
    hidden_dims: Tuple[int, ...] = (256, 256)


def _init_orthogonal(layer: nn.Linear, std: float = np.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    """Separate-head Actor-Critic network for discrete actions."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Tuple[int, ...]) -> None:
        super().__init__()
        actor_layers: list[nn.Module] = []
        critic_layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            actor_layers.extend([_init_orthogonal(nn.Linear(in_dim, h)), nn.Tanh()])
            critic_layers.extend([_init_orthogonal(nn.Linear(in_dim, h)), nn.Tanh()])
            in_dim = h

        actor_layers.append(_init_orthogonal(nn.Linear(in_dim, action_dim), std=0.01))
        critic_layers.append(_init_orthogonal(nn.Linear(in_dim, 1), std=1.0))

        self.actor = nn.Sequential(*actor_layers)
        self.critic = nn.Sequential(*critic_layers)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.get_value(obs)


class RolloutBuffer:
    """On-policy rollout buffer with Generalized Advantage Estimation (GAE)."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.log_probs = np.zeros((capacity,), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self.advantages = np.zeros((capacity,), dtype=np.float32)
        self.returns = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        last_gae = 0.0
        for step in reversed(range(self.ptr)):
            if step == self.ptr - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]

            delta = (
                self.rewards[step]
                + gamma * next_value * next_non_terminal
                - self.values[step]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae

        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]

    def reset(self) -> None:
        self.ptr = 0


class PPOAgent(BaseAgent):
    """Proximal Policy Optimization (PPO-Clip) agent."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: PPOConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config or PPOConfig()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.ac = ActorCritic(obs_dim, action_dim, self.config.hidden_dims).to(self.device)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=self.config.lr, eps=1e-5)
        self.buffer = RolloutBuffer(self.config.rollout_steps, obs_dim)

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.ac.actor(obs_t)
        if deterministic:
            return int(logits.argmax(dim=1).item())
        dist = Categorical(logits=logits)
        return int(dist.sample().item())

    @torch.no_grad()
    def select_action_with_value(self, obs: np.ndarray) -> Tuple[int, float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob, _, value = self.ac.get_action_and_value(obs_t)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def store_step(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.buffer.add(obs, action, log_prob, reward, done, value)

    def update(self, last_obs: np.ndarray, last_done: bool) -> Dict[str, float]:
        with torch.no_grad():
            last_val = (
                0.0
                if last_done
                else float(
                    self.ac.get_value(
                        torch.as_tensor(last_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    ).item()
                )
            )

        self.buffer.compute_gae(last_val, self.config.gamma, self.config.gae_lambda)
        n = self.buffer.ptr

        b_obs = torch.as_tensor(self.buffer.obs[:n], device=self.device)
        b_actions = torch.as_tensor(self.buffer.actions[:n], device=self.device)
        b_log_probs = torch.as_tensor(self.buffer.log_probs[:n], device=self.device)
        b_advantages = torch.as_tensor(self.buffer.advantages[:n], device=self.device)
        b_returns = torch.as_tensor(self.buffer.returns[:n], device=self.device)

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        indices = np.arange(n)
        for _ in range(self.config.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.config.minibatch_size):
                mb_idx = indices[start : start + self.config.minibatch_size]
                _, new_log_prob, entropy, new_value = self.ac.get_action_and_value(
                    b_obs[mb_idx], b_actions[mb_idx]
                )
                log_ratio = new_log_prob - b_log_probs[mb_idx]
                ratio = log_ratio.exp()

                mb_adv = b_advantages[mb_idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                )
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()
                value_loss = 0.5 * ((new_value - b_returns[mb_idx]) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    + self.config.vf_coef * value_loss
                    - self.config.ent_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy_loss.item())
                num_updates += 1

        self.buffer.reset()
        denom = max(1, num_updates)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ac": self.ac.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": self.config,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
            },
            path,
        )

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.ac.load_state_dict(ckpt["ac"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
