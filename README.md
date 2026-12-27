# Safe and Efficient Autonomous Driving with Deep Reinforcement Learning

Implementation of **Double DQN (DDQN)** and **Proximal Policy Optimization (PPO)** on Gymnasium `highway-v0` (`HighwayEnv`), with configurable reward shaping, traffic density evaluation, safety/efficiency telemetry, and GIF recording.

## Project Structure

- `src/envs/highway_wrapper.py`: `highway-v0` factory, custom reward modes (`default`, `efficiency`, `traffic_flow`, `safety`, `balanced`), and per-episode safety/efficiency metrics (`mean_speed`, `total_distance`, `completed`, `crashed`, `lane_changes`, `hard_brakes`, `near_collisions`).
- `src/agents/random_agent.py`: Uniform random baseline.
- `src/agents/ddqn.py`: Double DQN with replay buffer, target network, and linear epsilon decay.
- `src/agents/ppo.py`: Actor-Critic PPO with Generalized Advantage Estimation (GAE).
- `src/utils/`: Seeding, CSV/JSON logging, matplotlib plotting, and Pillow GIF recording.
- `scripts/inspect_env.py`: Inspect environment spaces and run the random baseline.
- `scripts/train.py`: Train `ddqn` or `ppo` across reward modes, traffic densities, and seeds.
- `scripts/evaluate.py`: Evaluate saved models across `low`, `medium`, and `high` traffic densities and record GIFs.
- `scripts/plot_results.py`: Generate learning curves (mean ± std across seeds).

The `traffic_flow` reward mode uses forward progress as a modest positive signal and penalizes hard braking (deceleration of at least 3 m/s²) and actual lane changes, with an additional penalty for rapid successive lane changes. This is a smooth-driving proxy; the environment does not directly measure traffic jams caused in surrounding traffic.

The `efficiency` mode rewards forward progress, includes a small keep-right preference, and applies a strong crash penalty. The `safety` mode penalizes crashes and near-collisions while allowing individual lane changes; only rapid successive lane changes are penalized.

## Setup

Activate the virtual environment in `project/` and install PyTorch (if not already installed):

```powershell
.\Scripts\python.exe -m pip install torch
```

## Quick Start

1. **Inspect environment & run random baseline**:
```powershell
.\Scripts\python.exe scripts/inspect_env.py --episodes 20 --density medium
```

2. **Train Double DQN and PPO**:
```powershell
.\Scripts\python.exe scripts/train.py --algo ddqn --reward-mode balanced --density medium --total-steps 40000 --seed 0
.\Scripts\python.exe scripts/train.py --algo ppo --reward-mode balanced --density medium --total-steps 40000 --seed 0
```

3. **Evaluate across traffic densities & record GIF**:
```powershell
.\Scripts\python.exe scripts/evaluate.py --algo ddqn --checkpoint results/ddqn_balanced_medium_seed0/best_model.pt --reward-mode balanced --save-gif
```

To evaluate final checkpoints for multiple seeds on the same held-out episodes and combine results:
```powershell
.\Scripts\python.exe scripts/evaluate_final_models.py --algo ddqn --reward-mode safety --training-density medium --training-seeds 0 1 --densities medium --episodes 50 --eval-seed 50000 --run-root .\results\custom_comparison --output-dir .\results\custom_comparison\ddqn_safety
```

Evaluate every completed default/custom model group and plot their held-out final metrics:
```powershell
.\Scripts\python.exe scripts/evaluate_final_comparison.py --training-seeds 0 1 --episodes 50 --eval-seed 50000
.\Scripts\python.exe scripts/plot_final_metrics.py
```

Run the matched 10k-step density-generalization study (DDQN default/efficiency/safety/traffic_flow with seeds 0/1; PPO default/traffic_flow with seed 0), then evaluate each final checkpoint on low, medium, and high traffic:
```powershell
.\Scripts\python.exe scripts/evaluate_density_generalization.py --mode all
```

The study writes training commands/status and checkpoint/config hashes to `results/density_generalization/training_manifest.json`, evaluation metrics to CSV/JSON, and train-density × evaluation-density heatmaps under `results/density_generalization/plots`. Matching medium-density final evaluations are reused when the checkpoint, seed, episode count, and evaluation seed match; use `--no-reuse-medium-cache` to rerun them. Matching incomplete training folders are moved to `results/density_generalization/incomplete_runs` before a fresh retry, preserving their partial logs.

## Hyperparameter sensitivity with Optuna

The Optuna study is separate from density generalization. It tunes the `safety` reward at `medium` density for DDQN and PPO, with 10 trials per algorithm and 10,000 training steps per trial by default. DDQN searches learning rate, discount factor (`gamma`), and epsilon-decay steps; PPO searches learning rate, `gamma`, and clipping parameter (`clip_eps`). Each trial uses training seed 0 and the same 10 medium-density evaluation episodes.

The two objectives are collision rate (minimize) and mean episode distance (maximize). Results are multi-objective Pareto fronts, not a ranking by mean reward. The script saves its resumable SQLite database, every trial's parameters/metrics/config/checkpoint hashes, per-algorithm trial and Pareto CSVs, Pareto plots, and a study summary under `results/hyperparameter_sensitivity/`.

Optuna is an optional dependency. Install it in the project environment and then run the study yourself:
```powershell
.\Scripts\python.exe -m pip install -r requirements-optuna.txt
.\Scripts\python.exe Scripts\tune_hyperparameters.py --trials 10 --steps 10000 --eval-episodes 10 --algorithms ddqn ppo
```

The second command starts training runs. Re-running it resumes the studies up to the requested total trial count; interrupted trials are marked failed while their partial files are preserved.

4. **Plot learning curves**:
```powershell
.\Scripts\python.exe scripts/plot_results.py --results-dir .\results\comparison .\results\custom_comparison
```

Plots are saved separately under each input directory (for example, `results/comparison/plots` and `results/custom_comparison/plots`).
