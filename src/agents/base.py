"""Base interface for autonomous driving agents."""

from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np


class BaseAgent(ABC):
    """Abstract base class for RL agents."""

    @abstractmethod
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        """Select a discrete action given an observation."""

    def save(self, path: Path) -> None:
        """Persist agent parameters to disk."""
        raise NotImplementedError

    def load(self, path: Path) -> None:
        """Load agent parameters from disk."""
        raise NotImplementedError
