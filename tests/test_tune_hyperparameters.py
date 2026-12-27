import csv
import tempfile
import unittest
from pathlib import Path

try:
    import optuna
    from optuna.distributions import FloatDistribution
except ImportError:
    optuna = None
    FloatDistribution = None

from Scripts.tune_hyperparameters import (
    build_train_command,
    create_trial_dir,
    export_study,
    read_final_metrics,
    suggest_parameters,
    trial_row,
)


class FixedTrial:
    def __init__(self):
        self.calls = []

    def suggest_float(self, name, low, high, **kwargs):
        self.calls.append((name, low, high, kwargs))
        return low

    def suggest_int(self, name, low, high, **kwargs):
        self.calls.append((name, low, high, kwargs))
        return low


class HyperparameterTuningTests(unittest.TestCase):
    def test_search_parameters_match_each_agent(self):
        ddqn_trial = FixedTrial()
        ppo_trial = FixedTrial()

        ddqn_params = suggest_parameters(ddqn_trial, "ddqn")
        ppo_params = suggest_parameters(ppo_trial, "ppo")

        self.assertEqual(set(ddqn_params), {"lr", "gamma", "eps_decay_steps"})
        self.assertEqual(set(ppo_params), {"lr", "gamma", "clip_eps"})
        self.assertEqual(ddqn_trial.calls[-1][1:], (2_500, 10_000, {"step": 2_500}))

    def test_build_training_command_passes_parameters_without_starting_training(self):
        command = build_train_command(
            "ppo",
            {"lr": 0.0002, "gamma": 0.98, "clip_eps": 0.15},
            seed=0,
            total_steps=10_000,
            eval_episodes=10,
            output_dir=Path("trial_output"),
        )

        self.assertIn("--reward-mode", command)
        self.assertEqual(command[command.index("--reward-mode") + 1], "safety")
        self.assertEqual(command[command.index("--density") + 1], "medium")
        self.assertEqual(command[command.index("--eval-freq") + 1], "10000")
        self.assertEqual(command[command.index("--clip-eps") + 1], "0.15")
        self.assertNotIn("--eps-decay-steps", command)

    def test_trial_directory_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            first = create_trial_dir(output_dir, "ddqn", 0)

            self.assertTrue(first.is_dir())
            with self.assertRaises(FileExistsError):
                create_trial_dir(output_dir, "ddqn", 0)

    def test_final_metrics_are_read_from_requested_training_step(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "eval_metrics.csv"
            path.write_text(
                "step,collision_rate,mean_distance\n"
                "5000,0.4,600\n"
                "10000,0.1,750\n",
                encoding="utf-8",
            )

            self.assertEqual(
                read_final_metrics(path, 10_000),
                {"collision_rate": 0.1, "mean_distance": 750.0},
            )
            with self.assertRaises(ValueError):
                read_final_metrics(path, 20_000)

    @unittest.skipIf(optuna is None, "Optuna is not installed in this environment")
    def test_study_export_contains_pareto_front_and_plot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            study = optuna.create_study(
                directions=["minimize", "maximize"],
                study_name="test_safety",
            )
            distribution = FloatDistribution(1e-4, 1e-3, log=True)
            points = [
                (0.1, 700.0),
                (0.2, 800.0),
                (0.3, 600.0),
            ]
            for index, values in enumerate(points):
                study.add_trial(
                    optuna.trial.create_trial(
                        params={"lr": 1e-4 * (index + 1)},
                        distributions={"lr": distribution},
                        values=values,
                        user_attrs={"mean_distance": values[1]},
                    )
                )

            summary = export_study(study, "ddqn", Path(temp_dir))
            study_dir = Path(temp_dir) / "ddqn"
            with (study_dir / "pareto_front.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                pareto_rows = list(csv.DictReader(stream))

            self.assertEqual(len(pareto_rows), 2)
            self.assertEqual(summary["pareto_trial_numbers"], [0, 1])
            self.assertTrue((study_dir / "trials.csv").is_file())
            self.assertTrue((study_dir / "pareto_front.png").is_file())
            self.assertTrue((study_dir / "summary.json").is_file())
            self.assertEqual(trial_row(study.trials[0], {0, 1})["is_pareto"], True)


if __name__ == "__main__":
    unittest.main()
