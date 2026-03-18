# Drone Swarm Navigation — Deep RL

4-drone swarm navigating to a target while maintaining square formation and avoiding obstacles.

**Algorithm:** PPO with parameter sharing (DTDE — Decentralized Training, Decentralized Execution)  
**Environment:** Custom PettingZoo ParallelEnv  
**Stack:** PettingZoo + SuperSuit + Stable-Baselines3

---

## Project Structure

```
drone_swarm/
├── env/
│   └── drone_swarm_env.py     # PettingZoo environment (physics, rewards, observations)
├── train.py                   # Training script
├── test.py                    # Testing script (all TESTING.md configurations)
├── test_wall_sliding.py       # Wall sliding demonstration with dense wall configs
├── plot_training.py           # Training curve plotter (matplotlib, no tensorboard needed)
├── requirements.txt
├── DEVLOG.md
└── TESTING.md
```

---

## Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Fix macOS SDL conflict (optional — removes noisy warnings)
pip uninstall opencv-python
pip install opencv-python-headless
```

---

## Quick Start

### 1. Train
```bash
# Default: 500k steps, 3 obstacles, wall sliding on
python train.py

# Recommended: longer run for stable convergence
python train.py --timesteps 3000000 --run_name my_run

# Without wall sliding (for TESTING.md comparison)
python train.py --no_wall_slide --run_name no_wall_slide
```

### 2. Plot training curves
```bash
# Plot most recent run → saved to plots/
python plot_training.py

# Plot specific run
python plot_training.py --run <run_name>

# Compare all runs side by side (useful for reward weight tuning)
python plot_training.py --compare

# Adjust smoothing window
python plot_training.py --window 50
```

Plots are saved to `plots/` as PNG files. Four panels: `ep_rew_mean`, `ep_len_mean`, `swarm/success_rate`, `swarm/collision_rate`. Reads VecMonitor CSV files directly — no tensorboard required. Episodes are sorted by timestamp for correct chronological order across parallel envs.


### 3. Test trained model
```bash
# Run all test configurations (maps to TESTING.md)
python test.py --model models/<run_name>/final_model

# Single configuration with rendering
python test.py --model models/<run_name>/final_model --config adversarial_gauntlet --render

# With wall sliding disabled
python test.py --model models/<run_name>/final_model --no_wall_slide

# Single config, wall sliding off, rendered
python test.py --model models/<run_name>/final_model --config two_corridor --render --no_wall_slide
```

Available test configs:
- `baseline_no_obstacles` — sanity check, no obstacles
- `single_direct_path` — obstacle blocking direct path
- `single_off_path` — obstacle off direct path
- `single_near_target` — obstacle adjacent to target
- `two_scattered` — two obstacles scattered
- `two_corridor` — two obstacles forming narrow corridor
- `three_scattered` — three obstacles scattered
- `three_clustered` — three obstacles grouped together
- `adversarial_near_start` — obstacle near spawn position
- `adversarial_gauntlet` — three obstacles on direct path

### 4. Wall sliding demonstration
```bash
# Compare ON vs OFF for all configs (default)
python test_wall_sliding.py --model models/<run_name>/final_model

# Only wall sliding OFF — observe behavior without wall sliding
python test_wall_sliding.py --model models/<run_name>/final_model --mode off

# Only wall sliding ON
python test_wall_sliding.py --model models/<run_name>/final_model --mode on --n_runs 5
```

Runs 5 configs specifically designed to force the swarm near grid boundaries. Render is always enabled. Reports `wall_contacts` metric (timesteps a drone is within 1 unit of grid boundary) alongside success rate and episode length.

`--mode` options: `both` (default — compare ON vs OFF), `on` (only wall sliding ON), `off` (only wall sliding OFF).  
Results saved to `testing/wall_sliding_<mode>.json`.

---

## Key Design Decisions

See `DEVLOG.md` for full reasoning. Summary:

| Decision | Choice | Reason |
|---|---|---|
| Agent structure | Decentralized, shared policy | Fixed formation + random obstacles → MARL with soft constraint |
| Training paradigm | PPO + parameter sharing (DTDE) | Simpler than MAPPO, effective for cooperative homogeneous agents |
| Formation constraint | Soft reward penalty | Handles any obstacle layout without unsolvable configurations |
| Observation | 26 dims, local + minimal global | Realistic local sensing + GPS/swarm center broadcast |
| Safety radius | Dynamic obstacle + fixed agent | Physics-motivated; decoupled to avoid formation collapse |
| Reward override on collision | Full episode override to R_COLLISION | Prevents "rush and crash" exploitation of goal progress reward |
| Survival reward | W_SURVIVE per step | Provides gradient signal even in collision episodes |
| Arrival threshold | 8.0 units | Larger zone handles angled wall approaches |
| Environment | Custom PettingZoo ParallelEnv | Full control over physics, rewards, observation design |

---

## Tunable Parameters

All key parameters are at the top of `env/drone_swarm_env.py`:

```python
# Safety radius
BASE_SAFETY_R  = 12.0   # obstacle warning zone base (large — agent feels obstacles early)
AGENT_SAFETY_R = 4.0    # inter-agent warning zone (fixed, < formation spacing)
SAFETY_K       = 1.0    # dynamic scaling with speed
MAX_EXTRA_R    = 8.0    # cap on dynamic extra radius

# Reward weights
W_GOAL         = 0.5    # goal progress (dense, shared)
W_FORMATION    = 0.05   # formation deviation penalty (dense, per-drone)
W_OBSTACLE     = 3.0    # obstacle proximity penalty (dense, per-drone)
W_AGENT        = 0.3    # inter-agent proximity penalty (dense, per-drone)
W_TIME         = 0.001  # time penalty per step
W_SURVIVE      = 0.1    # survival reward per step
R_GOAL_BONUS   = 25.0   # success bonus (sparse, shared)
R_COLLISION    = -15.0  # collision penalty — overrides full episode reward

ARRIVAL_THRESH = 8.0    # swarm center within this → success
```

**Tuning guide:**

| Symptom | Adjustment |
|---|---|
| Rushes to goal, ignores obstacles | Decrease `W_GOAL`, increase `W_OBSTACLE` |
| Crashes immediately every episode | Check `AGENT_SAFETY_R` < formation spacing (~7 units) |
| Freezes near obstacles | Decrease `W_OBSTACLE` or `BASE_SAFETY_R` |
| Flat reward, no learning gradient | Increase `W_SURVIVE`, check `R_COLLISION` magnitude |
| Cliff pattern in training | Train longer past the cliff |
| Formation completely ignored | Increase `W_FORMATION` |
| Stuck near walls, misses target | Increase `ARRIVAL_THRESH` |

Always change one parameter at a time and compare curves with `python plot_training.py --compare`.

---

## Logged Metrics

| Metric | Source | Description |
|---|---|---|
| `ep_rew_mean` | SB3 stdout | Mean episode reward (rolling) |
| `ep_len_mean` | SB3 stdout | Mean episode length |
| `swarm/success_rate` | SwarmMetricsCallback | % episodes reaching goal (last 100) |
| `swarm/collision_rate` | SwarmMetricsCallback | % episodes ending in collision (last 100) |
| `swarm/mean_ep_length` | SwarmMetricsCallback | Mean steps to termination (last 100) |

Test results are saved to `testing/test_results.json` after running `test.py`.  
Wall sliding results are saved to `testing/wall_sliding_<mode>.json` after running `test_wall_sliding.py`.

---
