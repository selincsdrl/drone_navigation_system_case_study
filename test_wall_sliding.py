"""
Wall Sliding Demonstration
--------------------------
Tests specifically designed to show the difference between wall sliding ON vs OFF.
Configs place obstacles near walls, forcing the swarm to navigate along boundaries.

Usage:
    python test_wall_sliding.py --model models/<run>/final_model
    python test_wall_sliding.py --model models/<run>/final_model --n_runs 10
"""

import argparse
import os
import json

import numpy as np
from stable_baselines3 import PPO

from env.drone_swarm_env import make_env, FORMATION_OFFSETS


# ── Wall Sliding Test Configurations ─────────────────────────────────────────
# These configs are designed to force the swarm near grid walls.
# Wall sliding impact is most visible when:
#   - Obstacle pushes swarm toward a wall
#   - Target requires navigating along a wall
#   - Swarm must hug a wall to reach the target

WALL_SLIDING_CONFIGS = {

    "wall_corner_target": {
        "description": "Target in corner, obstacle forces swarm toward wall",
        "config": {
            "drone_start": [15.0, 50.0],
            "target":      [90.0, 90.0],
            "obstacles":   [[50.0, 70.0], [60.0, 50.0]],
        },
        "n_obstacles": 2,
    },

    "wall_channel_horizontal": {
        "description": "Obstacles create horizontal channel near top wall",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[30.0, 60.0], [50.0, 65.0], [70.0, 60.0]],
        },
        "n_obstacles": 3,
    },

    "wall_channel_vertical": {
        "description": "Obstacles create vertical channel near right wall",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 85.0],
            "obstacles":   [[60.0, 30.0], [65.0, 50.0], [60.0, 70.0]],
        },
        "n_obstacles": 3,
    },

    "dense_center_wall_target": {
        "description": "Dense center obstacles force swarm to navigate via wall",
        "config": {
            "drone_start": [10.0, 50.0],
            "target":      [90.0, 50.0],
            "obstacles":   [
                [40.0, 40.0], [40.0, 60.0],
                [55.0, 35.0], [55.0, 65.0],
            ],
        },
        "n_obstacles": 4,
    },

    "wall_slide_direct": {
        "description": "Obstacle forces swarm directly into wall — clearest wall slide test",
        "config": {
            "drone_start": [15.0, 15.0],
            "target":      [85.0, 15.0],
            "obstacles":   [[40.0, 25.0], [60.0, 25.0]],
        },
        "n_obstacles": 2,
    },
}


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(model, config_data, wall_sliding=True):
    """Run one episode, return metrics."""
    env = make_env(
        n_obstacles=config_data["n_obstacles"],
        wall_sliding=wall_sliding,
        config=config_data["config"],
        render_mode="human",
    )

    obs_dict, _ = env.reset()
    agent_order  = list(obs_dict.keys())
    obs_arr      = np.array([obs_dict[a] for a in agent_order])
    last_obs     = obs_arr.copy()

    done         = False
    step_count   = 0
    success      = False
    collision    = False
    wall_contacts = 0
    form_devs    = []

    while not done:
        actions_arr, _ = model.predict(obs_arr, deterministic=True)
        actions = {a: actions_arr[i] for i, a in enumerate(agent_order)}

        obs_dict, rewards, terminations, truncations, infos = env.step(actions)
        step_count += 1

        # Count wall contacts — any drone at grid boundary
        for i in range(4):
            pos = env.positions[i]
            if pos[0] <= 1.0 or pos[0] >= 99.0 or pos[1] <= 1.0 or pos[1] >= 99.0:
                wall_contacts += 1

        center = env.positions.mean(axis=0)
        devs = [
            np.linalg.norm(env.positions[i] - (center + FORMATION_OFFSETS[i]))
            for i in range(4)
        ]
        form_devs.append(np.mean(devs))

        for a, info in infos.items():
            if "success"   in info: success   = True
            if "collision" in info: collision = True

        # Always render
        env.render()

        done = all(terminations.values()) or all(truncations.values())

        if not done:
            new_obs = []
            for i, a in enumerate(agent_order):
                if a in obs_dict:
                    last_obs[i] = obs_dict[a]
                new_obs.append(last_obs[i])
            obs_arr = np.array(new_obs)

    env.close()

    return {
        "success":       success,
        "collision":     collision,
        "truncated":     not success and not collision,
        "steps":         step_count,
        "wall_contacts": wall_contacts,
        "mean_form_dev": float(np.mean(form_devs)) if form_devs else 0.0,
    }


# ── Config evaluator ──────────────────────────────────────────────────────────

def evaluate_config(model, config_name, config_data, n_runs=10, wall_sliding=True):
    """Run n_runs episodes for one config."""
    label = "ON " if wall_sliding else "OFF"
    print(f"\n  Wall sliding {label} — {n_runs} runs:")

    results = []
    for run in range(n_runs):
        r = run_episode(model, config_data, wall_sliding=wall_sliding)
        results.append(r)
        status = "✓" if r["success"] else ("✗" if r["collision"] else "T")
        print(f"    Run {run+1:2d}: {status}  "
              f"steps={r['steps']:4d}  "
              f"wall_contacts={r['wall_contacts']:3d}  "
              f"form_dev={r['mean_form_dev']:.2f}")

    success_rate   = sum(r["success"]      for r in results) / n_runs
    collision_rate = sum(r["collision"]    for r in results) / n_runs
    mean_steps     = np.mean([r["steps"]         for r in results])
    mean_contacts  = np.mean([r["wall_contacts"] for r in results])
    mean_form_dev  = np.mean([r["mean_form_dev"] for r in results])

    print(f"\n    success={success_rate:.1%}  "
          f"collision={collision_rate:.1%}  "
          f"steps={mean_steps:.0f}  "
          f"wall_contacts={mean_contacts:.1f}  "
          f"form_dev={mean_form_dev:.2f}")

    return {
        "wall_sliding":   wall_sliding,
        "success_rate":   round(success_rate,        3),
        "collision_rate": round(collision_rate,       3),
        "mean_steps":     round(float(mean_steps),    1),
        "mean_contacts":  round(float(mean_contacts), 1),
        "mean_form_dev":  round(float(mean_form_dev), 3),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_wall_sliding_demo(model_path, n_runs=10, output_dir="testing", mode="both"):
    os.makedirs(output_dir, exist_ok=True)

    # mode: "both" = compare ON vs OFF, "on" = only ON, "off" = only OFF
    run_on  = mode in ("both", "on")
    run_off = mode in ("both", "off")

    print(f"\nLoading model: {model_path}")
    print(f"Mode: wall sliding {mode.upper()}")
    model = PPO.load(model_path)

    all_results = {}

    print("\n" + "="*60)
    print("WALL SLIDING DEMONSTRATION")
    print("Configs designed to force swarm near grid boundaries.")
    print("="*60)

    for config_name, config_data in WALL_SLIDING_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"[{config_name}]")
        print(f"  {config_data['description']}")
        print(f"  Obstacles: {config_data['n_obstacles']}")

        on  = evaluate_config(model, config_name, config_data,
                               n_runs=n_runs, wall_sliding=True)  if run_on  else None
        off = evaluate_config(model, config_name, config_data,
                               n_runs=n_runs, wall_sliding=False) if run_off else None

        result = {"description": config_data["description"]}
        if on:
            result["wall_slide_on"] = on
        if off:
            result["wall_slide_off"] = off
        if on and off:
            delta_success = on["success_rate"] - off["success_rate"]
            delta_steps   = on["mean_steps"]   - off["mean_steps"]
            result["delta_success"] = round(delta_success, 3)
            result["delta_steps"]   = round(delta_steps,   1)
            print(f"\n  Delta: success={delta_success:+.1%}  steps={delta_steps:+.1f}")

        all_results[config_name] = result

    # Summary table
    print("\n" + "="*80)
    print("WALL SLIDING SUMMARY")
    print("="*80)
    if mode == "both":
        print(f"{'Config':<30} {'ON success':>12} {'OFF success':>12} {'Delta':>8} {'Wall contacts ON':>17}")
        print("-"*80)
        for name, r in all_results.items():
            print(f"{name:<30} "
                  f"{r['wall_slide_on']['success_rate']:>11.1%}  "
                  f"{r['wall_slide_off']['success_rate']:>11.1%}  "
                  f"{r['delta_success']:>+7.1%}  "
                  f"{r['wall_slide_on']['mean_contacts']:>16.1f}")
    else:
        key   = "wall_slide_on" if mode == "on" else "wall_slide_off"
        label = "ON" if mode == "on" else "OFF"
        print(f"{'Config':<30} {f'Success ({label})':>14} {'Steps':>8} {'Wall contacts':>14}")
        print("-"*80)
        for name, r in all_results.items():
            print(f"{name:<30} "
                  f"{r[key]['success_rate']:>13.1%}  "
                  f"{r[key]['mean_steps']:>7.0f}  "
                  f"{r[key]['mean_contacts']:>13.1f}")
    print("="*80)

    results_path = os.path.join(output_dir, f"wall_sliding_{mode}.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return all_results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wall sliding demonstration test")
    parser.add_argument("--model",  type=str, required=True,
                        help="Path to saved model (without .zip)")
    parser.add_argument("--n_runs", type=int, default=10,
                        help="Episodes per config (default 10)")
    parser.add_argument("--output", type=str, default="testing",
                        help="Output directory for results JSON")
    parser.add_argument("--mode",   type=str, default="both",
                        choices=["both", "on", "off"],
                        help="both=compare ON vs OFF (default), on=only ON, off=only OFF")
    args = parser.parse_args()

    run_wall_sliding_demo(
        model_path=args.model,
        n_runs=args.n_runs,
        output_dir=args.output,
        mode=args.mode,
    )
