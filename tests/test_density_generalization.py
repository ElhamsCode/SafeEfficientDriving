import tempfile
import unittest
from pathlib import Path

import pandas as pd

from Scripts.evaluate_density_generalization import (
    archive_partial_run,
    cached_medium_row,
    run_config_matches,
    training_jobs,
)


class DensityGeneralizationTests(unittest.TestCase):
    def test_training_matrix_matches_selected_policies_and_seeds(self):
        jobs = training_jobs([0, 1], [0])

        self.assertEqual(len(jobs), 20)
        self.assertEqual(
            {job[:2] for job in jobs},
            {
                ("ddqn", "default"),
                ("ddqn", "efficiency"),
                ("ddqn", "safety"),
                ("ddqn", "traffic_flow"),
                ("ppo", "default"),
                ("ppo", "traffic_flow"),
            },
        )
        self.assertEqual({job[2] for job in jobs}, {"low", "high"})
        self.assertEqual(
            {job[3] for job in jobs if job[0] == "ddqn"}, {0, 1}
        )
        self.assertEqual(
            {job[3] for job in jobs if job[0] == "ppo"}, {0}
        )

    def test_run_config_requires_matching_ddqn_decay(self):
        config = {
            "algo": "ddqn",
            "reward_mode": "default",
            "density": "low",
            "seed": 0,
            "total_steps": 10_000,
            "hyperparameters": {"eps_decay_steps": 5_000},
        }

        self.assertTrue(run_config_matches(config, "ddqn", "default", "low", 0, 10_000))
        config["hyperparameters"]["eps_decay_steps"] = 2_000
        self.assertFalse(
            run_config_matches(config, "ddqn", "default", "low", 0, 10_000)
        )

    def test_partial_run_archive_preserves_files_for_restart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / "training" / "ddqn_traffic_flow_low_seed1"
            run_dir.mkdir(parents=True)
            (run_dir / "train_episodes.csv").write_text("step,episode\n2000,1\n")

            archived = archive_partial_run(
                run_dir, root / "incomplete_runs", "ddqn_traffic_flow_low_seed1"
            )

            self.assertFalse(run_dir.exists())
            self.assertEqual(
                (archived / "train_episodes.csv").read_text(),
                "step,episode\n2000,1\n",
            )

    def test_medium_cache_requires_matching_checkpoint_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "final_model.pt"
            checkpoint.write_bytes(b"model")
            cache = pd.DataFrame(
                [
                    {
                        "training_seed": 0,
                        "training_density": "medium",
                        "evaluation_seed": 50_000,
                        "checkpoint": str(checkpoint),
                        "algo": "ppo",
                        "reward_mode": "traffic_flow",
                        "density": "medium",
                        "episodes": 50,
                    }
                ]
            )
            args = (cache, checkpoint, "ppo", "traffic_flow", 0, 50, 50_000)

            self.assertIsNotNone(cached_medium_row(*args))
            self.assertIsNone(cached_medium_row(*args[:-2], 25, 50_000))
            self.assertIsNone(cached_medium_row(*args[:-1], 60_000))


if __name__ == "__main__":
    unittest.main()
