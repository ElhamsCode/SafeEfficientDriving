"""Wrapper and factory for Gymnasium HighwayEnv (highway-v0)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-v0)
import numpy as np


ACTION_NAMES: Dict[int, str] = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}

TRAFFIC_DENSITIES: Dict[str, float] = {
    "low": 0.5,
    "medium": 1.0,
    "high": 1.5,
}

REWARD_MODES = ("default", "efficiency", "traffic_flow", "safety", "balanced")

HARD_BRAKING_DECELERATION = 3.0


class HighwayMetricsWrapper(gym.Wrapper):
    """Wraps highway-v0 with optional custom rewards and safety/efficiency metrics."""

    def __init__(
        self,
        env: gym.Env,
        reward_mode: str = "default",
        flatten_obs: bool = True,
        near_collision_dist: float = 12.0,
        near_collision_ttc: float = 2.0,
    ) -> None:
        super().__init__(env)
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward_mode '{reward_mode}'. Choose from {REWARD_MODES}.")

        self.reward_mode = reward_mode
        self.flatten_obs = flatten_obs
        self.near_collision_dist = near_collision_dist
        self.near_collision_ttc = near_collision_ttc

        if flatten_obs:
            orig_space = env.observation_space
            flat_dim = int(np.prod(orig_space.shape))
            self.observation_space = gym.spaces.Box(
                low=orig_space.low.reshape(-1),
                high=orig_space.high.reshape(-1),
                shape=(flat_dim,),
                dtype=np.float32,
            )

        self._prev_x: float = 0.0
        self._prev_speed: float = 0.0
        self._prev_lane: int = 0
        self._steps_since_lane_change: int = 10
        self._ep_reward: float = 0.0
        self._ep_raw_reward: float = 0.0
        self._ep_speeds: list[float] = []
        self._ep_distance: float = 0.0
        self._ep_lane_changes: int = 0
        self._ep_hard_brakes: int = 0
        self._ep_near_collisions: int = 0
        self._ep_length: int = 0

    def _format_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        return arr.reshape(-1) if self.flatten_obs else arr

    def _compute_near_collision(self) -> bool:
        """Return True if a lead vehicle in the same lane is dangerously close."""
        ego = self.env.unwrapped.vehicle
        road = self.env.unwrapped.road
        ego_lane = ego.lane_index[2] if ego.lane_index else None
        ego_x = float(ego.position[0])
        ego_vx = float(ego.speed * np.cos(ego.heading))

        for other in road.vehicles:
            if other is ego:
                continue
            other_lane = other.lane_index[2] if other.lane_index else None
            if other_lane != ego_lane:
                continue
            dx = float(other.position[0]) - ego_x
            if 0.0 < dx < self.near_collision_dist:
                return True
            if dx > 0.0:
                other_vx = float(other.speed * np.cos(other.heading))
                rel_v = ego_vx - other_vx
                if rel_v > 0.5 and (dx / rel_v) < self.near_collision_ttc:
                    return True
        return False

    def _compute_custom_reward(
        self,
        raw_reward: float,
        info: Dict[str, Any],
        action: int,
        lane_changed: bool,
        near_collision: bool,
        step_distance: float = 0.0,
        time_delta: float = 1.0,
        hard_braking: bool = False,
    ) -> float:
        if self.reward_mode == "default":
            return raw_reward

        rewards_dict = info.get("rewards", {})
        crashed = bool(info.get("crashed", False))
        high_speed = float(rewards_dict.get("high_speed_reward", 0.0))
        right_lane = float(rewards_dict.get("right_lane_reward", 0.0))
        on_road = float(rewards_dict.get("on_road_reward", 1.0))

        # Penalize rapid back-to-back lane changes as aggressive driving
        aggressive_lc = lane_changed and self._steps_since_lane_change <= 2

        if self.reward_mode == "efficiency":
            # Reward progress, with a small keep-right preference and strong crash penalty.
            progress = np.clip(step_distance / (30.0 * time_delta), 0.0, 1.0)
            reward = 0.5 * float(progress) + 0.05 * right_lane
            if crashed:
                reward -= 5.0
        elif self.reward_mode == "traffic_flow":
            # Reward forward progress while discouraging hard braking and lane weaving.
            progress = np.clip(step_distance / (30.0 * time_delta), 0.0, 1.0)
            reward = 0.3 * float(progress)
            if crashed:
                reward -= 1.0
            if hard_braking:
                reward -= 0.2
            if lane_changed:
                reward -= 0.05
            if aggressive_lc:
                reward -= 0.15
        elif self.reward_mode == "safety":
            # Allow useful lane changes, but penalize rapid lane weaving.
            reward = 0.3 * high_speed + 0.1 * right_lane
            if crashed:
                reward -= 5.0
            if near_collision:
                reward -= 0.5
            if aggressive_lc:
                reward -= 0.25
        elif self.reward_mode == "balanced":
            # Reward C: trade-off between speed, safety, and smooth driving
            reward = 0.5 * high_speed + 0.1 * right_lane
            if crashed:
                reward -= 2.5
            if near_collision:
                reward -= 0.2
            if lane_changed:
                reward -= 0.05
            if aggressive_lc:
                reward -= 0.15
        else:
            reward = raw_reward

        if on_road < 1.0:
            reward -= 0.5

        return float(reward)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        ego = self.env.unwrapped.vehicle
        self._prev_x = float(ego.position[0])
        self._prev_speed = float(ego.speed)
        self._prev_lane = int(ego.lane_index[2]) if ego.lane_index else 0
        self._steps_since_lane_change = 10

        self._ep_reward = 0.0
        self._ep_raw_reward = 0.0
        self._ep_speeds = []
        self._ep_distance = 0.0
        self._ep_lane_changes = 0
        self._ep_hard_brakes = 0
        self._ep_near_collisions = 0
        self._ep_length = 0

        return self._format_obs(obs), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        ego = self.env.unwrapped.vehicle

        curr_x = float(ego.position[0])
        step_dist = max(0.0, curr_x - self._prev_x)
        self._prev_x = curr_x
        speed = float(info.get("speed", ego.speed))
        policy_frequency = float(
            getattr(self.env.unwrapped, "config", {}).get("policy_frequency", 1.0)
        )
        time_delta = 1.0 / policy_frequency
        deceleration = max(0.0, (self._prev_speed - speed) / time_delta)
        hard_braking = deceleration >= HARD_BRAKING_DECELERATION
        self._prev_speed = speed

        curr_lane = int(ego.lane_index[2]) if ego.lane_index else self._prev_lane
        lane_changed = curr_lane != self._prev_lane
        self._prev_lane = curr_lane

        near_collision = self._compute_near_collision()
        reward = self._compute_custom_reward(
            float(raw_reward),
            info,
            int(action),
            lane_changed,
            near_collision,
            step_distance=step_dist,
            time_delta=time_delta,
            hard_braking=hard_braking,
        )

        if lane_changed:
            self._steps_since_lane_change = 0
            self._ep_lane_changes += 1
        else:
            self._steps_since_lane_change += 1

        if near_collision:
            self._ep_near_collisions += 1

        if hard_braking:
            self._ep_hard_brakes += 1

        self._ep_speeds.append(speed)
        self._ep_distance += step_dist
        self._ep_reward += reward
        self._ep_raw_reward += float(raw_reward)
        self._ep_length += 1

        info["raw_env_reward"] = float(raw_reward)
        info["near_collision"] = near_collision
        info["lane_changed"] = lane_changed
        info["hard_braking"] = hard_braking
        info["deceleration_mps2"] = deceleration
        info["step_distance"] = step_dist

        if terminated or truncated:
            crashed = bool(info.get("crashed", False))
            on_road = bool(getattr(ego, "on_road", True))
            offroad = bool(terminated and not crashed and not on_road)
            timed_out = bool(truncated and not crashed)
            completed = int(timed_out and on_road)
            info["episode_metrics"] = {
                "total_reward": self._ep_reward,
                "raw_env_reward": self._ep_raw_reward,
                "mean_speed": float(np.mean(self._ep_speeds)) if self._ep_speeds else 0.0,
                "total_distance": self._ep_distance,
                "length": self._ep_length,
                "crashed": int(crashed),
                "offroad": int(offroad),
                "timed_out": int(timed_out),
                "completed": completed,
                "lane_changes": self._ep_lane_changes,
                "hard_brakes": self._ep_hard_brakes,
                "near_collisions": self._ep_near_collisions,
            }

        return self._format_obs(obs), reward, terminated, truncated, info


def make_highway_env(
    density: str | float = "medium",
    reward_mode: str = "default",
    duration: int = 40,
    lanes_count: int = 4,
    vehicles_count: int = 50,
    render_mode: Optional[str] = None,
    flatten_obs: bool = True,
    seed: Optional[int] = None,
) -> HighwayMetricsWrapper:
    """Create and configure a highway-v0 environment."""
    if isinstance(density, str):
        if density not in TRAFFIC_DENSITIES:
            raise ValueError(
                f"Unknown density '{density}'. Choose from {list(TRAFFIC_DENSITIES)} or pass a float."
            )
        density_val = TRAFFIC_DENSITIES[density]
    else:
        density_val = float(density)

    config: Dict[str, Any] = {
        "lanes_count": lanes_count,
        "vehicles_count": vehicles_count,
        "duration": duration,
        "vehicles_density": density_val,
        "offscreen_rendering": render_mode == "rgb_array",
    }

    env = gym.make("highway-v0", render_mode=render_mode, config=config)
    wrapped = HighwayMetricsWrapper(
        env,
        reward_mode=reward_mode,
        flatten_obs=flatten_obs,
    )
    if seed is not None:
        wrapped.reset(seed=seed)
    return wrapped
