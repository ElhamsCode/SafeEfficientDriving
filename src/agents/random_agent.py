"""Random baseline agent."""

import numpy as np
from .base import BaseAgent


class RandomAgent(BaseAgent):
    """Uniformly random discrete-action baseline."""

    def __init__(self, action_dim: int, seed: int | None = None) -> None:
        self.action_dim = action_dim
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        return int(self.rng.integers(0, self.action_dim))
