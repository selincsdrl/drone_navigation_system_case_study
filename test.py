"""
Testing Script
--------------
Runs controlled test configurations and logs results.
Maps directly to TESTING.md test cases.

Usage:
    python test.py --model models/<run_name>/final_model
    python test.py --model models/<run_name>/best/best_model --render
    python test.py --model models/<run_name>/final_model --record
"""

import argparse
import os
import json
import time
from collections import defaultdict

import numpy as np
from stable_baselines3 import PPO

from env.drone_swarm_env import make_env, GRID_SIZE


# ── Test Configurations ───────────────────────────────────────────────────────
# Each config is a controlled, reproducible test scenario.

TEST_CONFIGS = {

    # ── Category 1: Baseline ─────────────────────────────────────────────────
    "baseline_no_obstacles": {
        "description": "No obstacles — sanity check",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [],
        },
        "n_obstacles": 0,
    },

    # ── Category 2: Single Obstacle ──────────────────────────────────────────
    "single_direct_path": {
        "description": "Single obstacle blocking direct path",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[50.0, 50.0]],
        },
        "n_obstacles": 1,
    },
    "single_off_path": {
        "description": "Single obstacle off the direct path",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[30.0, 70.0]],
        },
        "n_obstacles": 1,
    },
    "single_near_target": {
        "description": "Single obstacle near the target",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[72.0, 72.0]],
        },
        "n_obstacles": 1,
    },

    # ── Category 3: Two Obstacles ─────────────────────────────────────────────
    "two_scattered": {
        "description": "Two obstacles scattered randomly",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[35.0, 55.0], [65.0, 40.0]],
        },
        "n_obstacles": 2,
    },
    "two_corridor": {
        "description": "Two obstacles forming a narrow corridor",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[50.0, 60.0], [50.0, 40.0]],
        },
        "n_obstacles": 2,
    },

    # ── Category 4: Three Obstacles ───────────────────────────────────────────
    "three_scattered": {
        "description": "Three obstacles scattered",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[35.0, 45.0], [60.0, 55.0], [50.0, 25.0]],
        },
        "n_obstacles": 3,
    },
    "three_clustered": {
        "description": "Three obstacles clustered together",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[50.0, 50.0], [58.0, 50.0], [54.0, 57.0]],
        },
        "n_obstacles": 3,
    },

    # ── Category 5: Adversarial ───────────────────────────────────────────────
    "adversarial_near_start": {
        "description": "Obstacle near starting position — immediate reaction test",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[28.0, 22.0]],
        },
        "n_obstacles": 1,
    },
    "adversarial_gauntlet": {
        "description": "Three obstacles on direct path — maximum avoidance test",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[35.0, 35.0], [50.0, 50.0], [65.0, 65.0]],
        },
        "n_obstacles": 3,
    },
}


# ── Single episode runner ─────────────────────────────────────────────────────

def run_episode(model, config_name, config_data, wall_sliding=True,
                render=False, record_frames=False):
    """
    Run one episode with a fixed config. Returns metrics dict.
    """
    env = make_env(
        n_obstacles=config_data["n_obstacles"],
        wall_sliding=wall_sliding,
        config=config_data["config"],
    )

    obs_dict, _ = env.reset()
    agent_order = list(obs_dict.keys())

    # Build flat obs array matching SB3 expectation
    # (agents are stacked as separate "instances")
    obs_arr  = np.array([obs_dict[a] for a in agent_order])
    last_obs = obs_arr.copy()   # cache for terminated agents (see below)

    done         = False
    step_count   = 0
    total_reward = 0.0
    success      = False
    collision    = False
    form_devs    = []
    frames       = []

    while not done:
        # Get actions from shared policy
        actions_arr, _ = model.predict(obs_arr, deterministic=True)
        actions = {a: actions_arr[i] for i, a in enumerate(agent_order)}

        obs_dict, rewards, terminations, truncations, infos = env.step(actions)

        total_reward += sum(rewards.values()) / len(rewards)
        step_count   += 1

        # Track formation deviation
        center = env.positions.mean(axis=0)
        from env.drone_swarm_env import FORMATION_OFFSETS
        devs = [
            np.linalg.norm(env.positions[i] - (center + FORMATION_OFFSETS[i]))
            for i in range(4)
        ]
        form_devs.append(np.mean(devs))

        # Check terminal info — use key presence not truthiness
        for a, info in infos.items():
            if "success"   in info: success   = True
            if "collision" in info: collision = True

        # Render / record
        if render or record_frames:
            frame = env.render()
            if record_frames:
                frames.append(frame)

        # Done when all agents terminated/truncated
        done = all(terminations.values()) or all(truncations.values())

        if not done:
            # Use last valid observation for terminated agents.
            # Zeros would be out-of-distribution and produce invalid actions.
            new_obs = []
            for i, a in enumerate(agent_order):
                if a in obs_dict:
                    last_obs[i] = obs_dict[a]
                new_obs.append(last_obs[i])
            obs_arr = np.array(new_obs)

    env.close()

    return {
        "success":          success,
        "collision":        collision,
        "truncated":        not success and not collision,
        "steps":            step_count,
        "total_reward":     total_reward,
        "mean_form_dev":    float(np.mean(form_devs)) if form_devs else 0.0,
        "max_form_dev":     float(np.max(form_devs))  if form_devs else 0.0,
        "frames":           frames,
    }


# ── Multi-run evaluator ───────────────────────────────────────────────────────

def evaluate_config(model, config_name, config_data, n_runs=20,
                    wall_sliding=True, render=False, record_frames=False):
    """Run n_runs episodes for one config, return aggregated metrics."""
    results = []
    for run in range(n_runs):
        r = run_episode(model, config_name, config_data,
                        wall_sliding=wall_sliding, render=render,
                        record_frames=record_frames)
        results.append(r)
        status = "✓" if r["success"] else ("✗" if r["collision"] else "T")
        print(f"  Run {run+1:2d}/{n_runs}: {status}  "
              f"steps={r['steps']:4d}  "
              f"form_dev={r['mean_form_dev']:.2f}  "
              f"reward={r['total_reward']:.1f}")

    success_rate   = sum(r["success"]   for r in results) / n_runs
    collision_rate = sum(r["collision"] for r in results) / n_runs
    truncate_rate  = sum(r["truncated"] for r in results) / n_runs
    mean_steps     = np.mean([r["steps"]         for r in results])
    mean_form_dev  = np.mean([r["mean_form_dev"] for r in results])
    mean_reward    = np.mean([r["total_reward"]  for r in results])

    summary = {
        "config":         config_name,
        "description":    config_data["description"],
        "n_runs":         n_runs,
        "success_rate":   round(success_rate,   3),
        "collision_rate": round(collision_rate, 3),
        "truncate_rate":  round(truncate_rate,  3),
        "mean_steps":     round(float(mean_steps),    1),
        "mean_form_dev":  round(float(mean_form_dev), 3),
        "mean_reward":    round(float(mean_reward),   2),
    }

    print(f"\n  Summary: success={success_rate:.1%}  "
          f"collision={collision_rate:.1%}  "
          f"mean_steps={mean_steps:.0f}  "
          f"form_dev={mean_form_dev:.2f}\n")

    return summary


# ── Wall sliding comparison ───────────────────────────────────────────────────

def wall_sliding_comparison(model, n_runs=20, record_frames=False):
    """
    Compare same config with wall sliding on vs off.
    Uses two_corridor — obstacles force the swarm toward walls,
    making wall sliding behavior most likely to be triggered.
    """
    config_name = "two_corridor"
    config_data  = TEST_CONFIGS[config_name]

    print("\n" + "="*50)
    print("WALL SLIDING COMPARISON")
    print("="*50)

    print("\n--- Wall Sliding: ON ---")
    results_on  = evaluate_config(model, config_name, config_data,
                                   n_runs=n_runs, wall_sliding=True,
                                   record_frames=record_frames)

    print("\n--- Wall Sliding: OFF ---")
    results_off = evaluate_config(model, config_name, config_data,
                                   n_runs=n_runs, wall_sliding=False,
                                   record_frames=record_frames)

    comparison = {
        "wall_sliding_on":  results_on,
        "wall_sliding_off": results_off,
        "delta_success":    round(results_on["success_rate"] - results_off["success_rate"], 3),
        "delta_steps":      round(results_on["mean_steps"]   - results_off["mean_steps"],   1),
    }

    print(f"\n  Wall sliding ON  → success={results_on['success_rate']:.1%}  "
          f"steps={results_on['mean_steps']:.0f}")
    print(f"  Wall sliding OFF → success={results_off['success_rate']:.1%}  "
          f"steps={results_off['mean_steps']:.0f}")

    return comparison


# ── Main test runner ──────────────────────────────────────────────────────────

def run_all_tests(model_path, n_runs=20, render=False, record=False,
                  output_dir="testing"):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nLoading model: {model_path}")
    model = PPO.load(model_path)

    all_results = {}

    print("\n" + "="*50)
    print("RUNNING ALL TEST CONFIGURATIONS")
    print("="*50)

    for config_name, config_data in TEST_CONFIGS.items():
        print(f"\n[{config_name}]")
        print(f"  {config_data['description']}")
        print(f"  Obstacles: {config_data['n_obstacles']}")
        print("-" * 40)

        summary = evaluate_config(
            model, config_name, config_data,
            n_runs=n_runs, wall_sliding=True, render=render,
            record_frames=record
        )
        all_results[config_name] = summary

    # Wall sliding comparison
    ws_comparison = wall_sliding_comparison(model, n_runs=n_runs, record_frames=record)
    all_results["wall_sliding_comparison"] = ws_comparison

    # Save results to JSON
    results_path = os.path.join(output_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Print final summary table
    print_summary_table(all_results)

    return all_results


def print_summary_table(results):
    print("\n" + "="*80)
    print("FINAL TEST SUMMARY")
    print("="*80)
    print(f"{'Config':<35} {'Success':>8} {'Collision':>10} {'Steps':>8} {'FormDev':>9}")
    print("-"*80)

    for name, r in results.items():
        if name == "wall_sliding_comparison":
            continue
        print(f"{name:<35} "
              f"{r['success_rate']:>7.1%}  "
              f"{r['collision_rate']:>9.1%}  "
              f"{r['mean_steps']:>7.0f}  "
              f"{r['mean_form_dev']:>8.3f}")

    print("="*80)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test drone swarm agent")
    parser.add_argument("--model",   type=str, required=True,
                        help="Path to saved model (without .zip)")
    parser.add_argument("--n_runs",  type=int, default=20,
                        help="Episodes per config")
    parser.add_argument("--render",  action="store_true",
                        help="Show pygame window during testing")
    parser.add_argument("--record",  action="store_true",
                        help="Record video frames")
    parser.add_argument("--config",  type=str, default=None,
                        help="Run single config by name (optional)")
    args = parser.parse_args()

    if args.config:
        # Single config mode
        model = PPO.load(args.model)
        if args.config not in TEST_CONFIGS:
            print(f"Unknown config: {args.config}")
            print(f"Available: {list(TEST_CONFIGS.keys())}")
        else:
            evaluate_config(
                model, args.config, TEST_CONFIGS[args.config],
                n_runs=args.n_runs, wall_sliding=True, render=args.render
            )
    else:
        run_all_tests(
            model_path=args.model,
            n_runs=args.n_runs,
            render=args.render,
            record=args.record,
        )
