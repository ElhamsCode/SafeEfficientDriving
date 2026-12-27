"""RL agents for HighwayEnv."""

from .base import BaseAgent
from .random_agent import RandomAgent

__all__ = ["BaseAgent", "RandomAgent", "DDQNAgent", "DDQNConfig", "PPOAgent", "PPOConfig"]


def __getattr__(name: str):
    if name in ("DDQNAgent", "DDQNConfig"):
        from .ddqn import DDQNAgent, DDQNConfig

        return DDQNAgent if name == "DDQNAgent" else DDQNConfig
    if name in ("PPOAgent", "PPOConfig"):
        from .ppo import PPOAgent, PPOConfig

        return PPOAgent if name == "PPOAgent" else PPOConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
