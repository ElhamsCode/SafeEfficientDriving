import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from src.agents.ddqn import ReplayBuffer as DDQNReplayBuffer
from src.agents.ppo import RolloutBuffer
from src.envs.highway_wrapper import HighwayMetricsWrapper


class FakeLaneIndex:
    def __getitem__(self, index):
        if index == 2:
            return 1
        raise IndexError(index)


class FakeVehicle:
    lane_index = FakeLaneIndex()
    position = np.array([0.0, 0.0])
    speed = 20.0
    heading = 0.0
    on_road = True


class FakeRoad:
    vehicles = []


class FakeHighwayEnv(gym.Env):
    observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Discrete(5)

    def __init__(self):
        super().__init__()
        self.vehicle = FakeVehicle()
        self.road = FakeRoad()
        self.config = {"policy_frequency": 1}
        self.vehicle.position = np.array([0.0, 0.0])
        self.vehicle.on_road = True
        self._crashed = False
        self._offroad = False
        self._next_speed = None

    @property
    def unwrapped(self):
        return self

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.vehicle.position = np.array([0.0, 0.0])
        self.vehicle.on_road = True
        self._crashed = False
        self._offroad = False
        self._next_speed = None
        return np.zeros(4, dtype=np.float32), {}

    def set_outcome(self, crashed=False, offroad=False):
        self._crashed = crashed
        self._offroad = offroad
        self.vehicle.on_road = not offroad

    def step(self, action):
        obs = np.zeros(4, dtype=np.float32)
        vehicle = self.vehicle
        vehicle.position = vehicle.position + np.array([5.0, 0.0])
        vehicle.speed = 20.0 if self._next_speed is None else self._next_speed
        self._next_speed = None
        terminated = self._crashed or self._offroad
        truncated = False
        info = {
            "crashed": self._crashed,
            "speed": vehicle.speed,
            "rewards": {
                "high_speed_reward": 1.0,
                "right_lane_reward": 0.5,
                "on_road_reward": 0.0 if self._offroad else 1.0,
            },
        }
        return obs, 1.0, terminated, truncated, info


class HighwayMetricsWrapperTests(unittest.TestCase):
    def make_wrapper(self):
        env = FakeHighwayEnv()
        return HighwayMetricsWrapper(env, reward_mode="default")

    def test_timeout_is_completed_not_crashed(self):
        wrapper = self.make_wrapper()
        wrapper.reset(seed=0)
        wrapper.env.step = lambda action: (
            np.zeros(4, dtype=np.float32),
            1.0,
            False,
            True,
            {
                "crashed": False,
                "speed": 20.0,
                "rewards": {
                    "high_speed_reward": 1.0,
                    "right_lane_reward": 0.5,
                    "on_road_reward": 1.0,
                },
            },
        )

        _, _, terminated, truncated, info = wrapper.step(1)

        metrics = info["episode_metrics"]
        self.assertTrue(terminated is False)
        self.assertTrue(truncated)
        self.assertEqual(metrics["completed"], 1)
        self.assertEqual(metrics["timed_out"], 1)
        self.assertEqual(metrics["crashed"], 0)
        self.assertEqual(metrics["offroad"], 0)

    def test_crash_is_not_completed(self):
        wrapper = self.make_wrapper()
        wrapper.reset(seed=0)
        wrapper.env.set_outcome(crashed=True)

        _, _, terminated, truncated, info = wrapper.step(1)

        metrics = info["episode_metrics"]
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(metrics["completed"], 0)
        self.assertEqual(metrics["timed_out"], 0)
        self.assertEqual(metrics["crashed"], 1)
        self.assertEqual(metrics["offroad"], 0)

    def test_offroad_is_distinct_from_collision(self):
        wrapper = self.make_wrapper()
        wrapper.reset(seed=0)
        wrapper.env.set_outcome(offroad=True)

        _, _, terminated, truncated, info = wrapper.step(1)

        metrics = info["episode_metrics"]
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(metrics["completed"], 0)
        self.assertEqual(metrics["timed_out"], 0)
        self.assertEqual(metrics["crashed"], 0)
        self.assertEqual(metrics["offroad"], 1)

    def test_lane_change_action_without_lane_change_is_not_overcounted(self):
        wrapper = self.make_wrapper()
        wrapper.reset(seed=0)

        _, _, terminated, truncated, info = wrapper.step(0)

        self.assertEqual(info["lane_changed"], False)

    def test_near_collision_detected_only_in_same_lane(self):
        wrapper = self.make_wrapper()
        ego = wrapper.env.unwrapped.vehicle
        ego.position = np.array([10.0, 0.0])
        ego.speed = 20.0
        ego.heading = 0.0

        ego_lane = SimpleNamespace(
            lane_index=(0, 0, 1),
            position=np.array([15.0, 0.0]),
            speed=10.0,
            heading=0.0,
        )
        other_lane = SimpleNamespace(
            lane_index=(0, 0, 2),
            position=np.array([15.0, 0.0]),
            speed=10.0,
            heading=0.0,
        )

        wrapper.env.unwrapped.road.vehicles = [ego, ego_lane]
        self.assertTrue(wrapper._compute_near_collision())

        wrapper.env.unwrapped.road.vehicles = [ego, other_lane]
        self.assertFalse(wrapper._compute_near_collision())

    def test_safety_reward_penalizes_crash_and_near_collision(self):
        wrapper = HighwayMetricsWrapper(self.make_wrapper().env, reward_mode="safety")
        info = {
            "crashed": True,
            "rewards": {
                "high_speed_reward": 1.0,
                "right_lane_reward": 0.5,
                "on_road_reward": 1.0,
            },
        }

        crash_reward = wrapper._compute_custom_reward(
            raw_reward=1.0,
            info=info,
            action=1,
            lane_changed=False,
            near_collision=True,
        )

        self.assertEqual(crash_reward, -5.15)

    def test_safety_mode_allows_single_lane_change_but_penalizes_rapid_repeat(self):
        wrapper = HighwayMetricsWrapper(self.make_wrapper().env, reward_mode="safety")
        info = {
            "crashed": False,
            "rewards": {
                "high_speed_reward": 1.0,
                "right_lane_reward": 0.5,
                "on_road_reward": 1.0,
            },
        }

        single_change_reward = wrapper._compute_custom_reward(
            0.0, info, 0, lane_changed=True, near_collision=False
        )
        wrapper._steps_since_lane_change = 1
        rapid_repeat_reward = wrapper._compute_custom_reward(
            0.0, info, 0, lane_changed=True, near_collision=False
        )

        self.assertAlmostEqual(single_change_reward, 0.35)
        self.assertAlmostEqual(rapid_repeat_reward, 0.10)

    def test_efficiency_reward_values_progress_and_strongly_penalizes_crash(self):
        wrapper = HighwayMetricsWrapper(self.make_wrapper().env, reward_mode="efficiency")
        info = {
            "crashed": False,
            "rewards": {
                "high_speed_reward": 1.0,
                "right_lane_reward": 0.5,
                "on_road_reward": 1.0,
            },
        }

        progress_reward = wrapper._compute_custom_reward(
            0.0,
            info,
            1,
            lane_changed=False,
            near_collision=False,
            step_distance=15.0,
        )
        info["crashed"] = True
        crash_reward = wrapper._compute_custom_reward(
            0.0,
            info,
            1,
            lane_changed=False,
            near_collision=False,
            step_distance=15.0,
        )

        self.assertAlmostEqual(progress_reward, 0.275)
        self.assertAlmostEqual(crash_reward, -4.725)

    def test_collision_metric_comes_from_environment_crash_flag(self):
        wrapper = self.make_wrapper()
        wrapper.reset(seed=0)
        wrapper.env.set_outcome(crashed=True)

        _, _, terminated, truncated, info = wrapper.step(1)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["crashed"], True)
        self.assertEqual(info["episode_metrics"]["crashed"], 1)
        self.assertEqual(info["episode_metrics"]["completed"], 0)

    def test_traffic_flow_reward_penalizes_hard_braking_and_lane_changes(self):
        wrapper = HighwayMetricsWrapper(self.make_wrapper().env, reward_mode="traffic_flow")
        info = {
            "crashed": False,
            "rewards": {
                "high_speed_reward": 1.0,
                "right_lane_reward": 1.0,
                "on_road_reward": 1.0,
            },
        }

        reward = wrapper._compute_custom_reward(
            raw_reward=1.0,
            info=info,
            action=1,
            lane_changed=True,
            near_collision=False,
            step_distance=30.0,
            hard_braking=True,
        )

        self.assertAlmostEqual(reward, 0.05)

    def test_traffic_flow_detects_deceleration_in_meters_per_second_squared(self):
        wrapper = HighwayMetricsWrapper(self.make_wrapper().env, reward_mode="traffic_flow")
        wrapper.reset(seed=0)
        wrapper.env._next_speed = 16.0

        _, reward, _, _, info = wrapper.step(1)

        self.assertEqual(info["deceleration_mps2"], 4.0)
        self.assertTrue(info["hard_braking"])
        self.assertAlmostEqual(reward, -0.15)


class TerminalStateTests(unittest.TestCase):
    def test_ddqn_replay_buffer_preserves_truncated_done_state(self):
        buffer = DDQNReplayBuffer(capacity=2, obs_dim=2)
        buffer.add(
            obs=np.array([0.0, 0.0], dtype=np.float32),
            action=1,
            reward=1.0,
            next_obs=np.array([1.0, 1.0], dtype=np.float32),
            done=True,
        )

        _, _, _, _, dones = buffer.sample(batch_size=1, device=torch.device("cpu"))

        self.assertEqual(dones.item(), 1.0)

    def test_ppo_gae_does_not_bootstrap_after_terminal_step(self):
        buffer = RolloutBuffer(capacity=3, obs_dim=2)
        buffer.add(
            obs=np.array([0.0, 0.0], dtype=np.float32),
            action=0,
            log_prob=-1.0,
            reward=1.0,
            done=False,
            value=1.0,
        )
        buffer.add(
            obs=np.array([1.0, 1.0], dtype=np.float32),
            action=1,
            log_prob=-1.0,
            reward=1.0,
            done=False,
            value=1.0,
        )
        buffer.add(
            obs=np.array([2.0, 2.0], dtype=np.float32),
            action=2,
            log_prob=-1.0,
            reward=1.0,
            done=True,
            value=1.0,
        )

        buffer.compute_gae(last_value=0.0, gamma=1.0, gae_lambda=1.0)

        np.testing.assert_allclose(buffer.advantages[: buffer.ptr], [2.0, 1.0, 0.0])
        np.testing.assert_allclose(buffer.returns[: buffer.ptr], [3.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
