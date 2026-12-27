"""HighwayEnv configuration, custom reward shaping, and safety/efficiency metrics."""

from .highway_wrapper import (
    ACTION_NAMES,
    REWARD_MODES,
    TRAFFIC_DENSITIES,
    HighwayMetricsWrapper,
    make_highway_env,
)

__all__ = [
    "ACTION_NAMES",
    "REWARD_MODES",
    "TRAFFIC_DENSITIES",
    "HighwayMetricsWrapper",
    "make_highway_env",
]
