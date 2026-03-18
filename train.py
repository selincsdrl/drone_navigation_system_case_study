"""
Training Script
---------------
PPO with parameter sharing via PettingZoo + SuperSuit + Stable-Baselines3.

Each drone is treated as a separate environment instance sharing one policy.
This is DTDE (Decentralized Training, Decentralized Execution) with shared weights.

SuperSuit pipeline (correct order per official PettingZoo docs):
    env = YourParallelEnv()
    env = ss.pettingzoo_env_to_vec_env_v1(env)   ← convert agents → vec env instances
    env = ss.concat_vec_envs_v1(env, N, ...)      ← pass INSTANCE not callable

Usage:
    python train.py
    python train.py --timesteps 1000000 --n_obstacles 3
    tensorboard --logdir logs/
"""

import argparse
import os
import time

import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import VecMonitor

from env.drone_swarm_env import make_env


# ── Custom Callback: log swarm-specific metrics ──────────────────────────────

class SwarmMetricsCallback(BaseCallback):
    """
    Logs swarm-specific metrics to tensorboard:
    - swarm/success_rate   (rolling 100-episode mean)
    - swarm/collision_rate (rolling 100-episode mean)
    - swarm/mean_ep_length (rolling 100-episode mean)

    Uses key presence checks ("key" in info) rather than truthiness
    (info.get("key")) to avoid undercounting — info.get() returns None
    for missing keys AND False for explicitly False values, both falsy.
    Key presence unambiguously detects terminal info flags from the env.

    Episode lengths come from VecMonitor via info["episode"]["l"].
    Success/collision flags come from env infos at termination.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_successes  = []
        self.episode_lengths    = []
        self.episode_collisions = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            # VecMonitor provides episode stats at episode end via "episode" key.
            # Success/collision flags are provided by env at termination.
            # We pair them: an episode is either success, collision, or timeout.
            # All three are tracked with the same denominator — total episodes.
            if "episode" in info:
                l = info["episode"]["l"]
                self.episode_lengths.append(l)

                # Determine outcome — mutually exclusive
                if "success" in info:
                    self.episode_successes.append(1)
                    self.episode_collisions.append(0)
                elif "collision" in info:
                    self.episode_successes.append(0)
                    self.episode_collisions.append(1)
                else:
                    # Timeout — neither success nor collision
                    self.episode_successes.append(0)
                    self.episode_collisions.append(0)

        if self.n_calls % 1000 == 0 and len(self.episode_successes) > 0:
            n = min(len(self.episode_successes), 100)
            self.logger.record("swarm/success_rate",
                               sum(self.episode_successes[-n:]) / n)
            self.logger.record("swarm/collision_rate",
                               sum(self.episode_collisions[-n:]) / n)
            if self.episode_lengths:
                nl = min(len(self.episode_lengths), 100)
                self.logger.record("swarm/mean_ep_length",
                                   sum(self.episode_lengths[-nl:]) / nl)
        return True


# ── Environment builder ───────────────────────────────────────────────────────

def build_vec_env(n_obstacles=3, wall_sliding=True, n_envs=4, seed=0, monitor_path=None):
    """
    Build vectorized training env for SB3.

    Correct SuperSuit pattern (from official PettingZoo docs):
      1. Create the parallel env instance
      2. Wrap with pettingzoo_env_to_vec_env_v1  → each agent = 1 vec env slot
      3. Pass the WRAPPED INSTANCE to concat_vec_envs_v1 (not a callable)

    seed: passed to make_env for reproducibility.
    monitor_path: if provided, VecMonitor writes episode stats CSV here.
    """
    env = make_env(n_obstacles=n_obstacles, wall_sliding=wall_sliding, seed=seed)
    env = ss.pettingzoo_env_to_vec_env_v1(env)  # 1 env → N_DRONES slots (4)
    env = ss.concat_vec_envs_v1(env, n_envs, num_cpus=1,
                                 base_class="stable_baselines3")  # → N_DRONES × n_envs total slots
    env = VecMonitor(env, filename=monitor_path)
    return env


def build_eval_vec_env(n_obstacles=3, wall_sliding=True, seed=0, monitor_path=None):
    """Single-copy eval env. Uses seed+1 to differ from training env."""
    env = make_env(n_obstacles=n_obstacles, wall_sliding=wall_sliding, seed=seed+1)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1,
                                 base_class="stable_baselines3")
    env = VecMonitor(env, filename=monitor_path)
    return env


# ── Main training function ────────────────────────────────────────────────────

def train(
    timesteps=500_000,
    n_obstacles=3,
    wall_sliding=True,
    n_envs=4,
    seed=0,
    log_dir="logs",
    model_dir="models",
    run_name=None,
):
    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    if run_name is None:
        run_name = f"ppo_drone_obs{n_obstacles}_{int(time.time())}"

    print(f"\n{'='*50}")
    print(f"Training run: {run_name}")
    print(f"Timesteps:    {timesteps:,}")
    print(f"Obstacles:    {n_obstacles}")
    print(f"Wall sliding: {wall_sliding}")
    print(f"Parallel envs:{n_envs}")
    print(f"{'='*50}\n")

    monitor_dir = os.path.join(log_dir, run_name)
    os.makedirs(monitor_dir, exist_ok=True)
    train_env = build_vec_env(n_obstacles, wall_sliding, n_envs, seed=seed,
                              monitor_path=os.path.join(monitor_dir, "train"))
    eval_env  = build_eval_vec_env(n_obstacles, wall_sliding, seed=seed,
                                   monitor_path=os.path.join(monitor_dir, "eval"))

    run_model_dir = os.path.join(model_dir, run_name)
    os.makedirs(run_model_dir, exist_ok=True)

    # Callback frequency scales by n_envs × N_DRONES because SuperSuit
    # multiplies vec env slots: total slots = n_envs × N_DRONES = n_envs × 4
    # Without this correction, checkpoints and evals are 4x too infrequent
    # relative to actual environment interactions.
    from env.drone_swarm_env import N_DRONES as _N_DRONES
    effective_envs = n_envs * _N_DRONES

    checkpoint_cb = CheckpointCallback(
        save_freq=50_000 // effective_envs,
        save_path=run_model_dir,
        name_prefix="drone_ppo",
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(run_model_dir, "best"),
        log_path=os.path.join(log_dir, run_name),
        eval_freq=25_000 // effective_envs,
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    swarm_cb = SwarmMetricsCallback()

    # PPO — MLP policy, 2 hidden layers of 128
    # Small network is appropriate for 26-dim observation
    #
    # Effective rollout size note:
    #   SuperSuit treats each agent as a separate vec env slot.
    #   Total vec env size = N_DRONES × n_envs = 4 × 4 = 16
    #   Rollout buffer = n_steps × 16 = 2048 × 16 = 32768 transitions per update
    #   This is large — good for stable PPO gradients but memory-heavy.
    #   Reduce n_envs or n_steps if memory is a constraint.
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate= 3e-4,
        n_steps=2048,
        batch_size=1024,       # 32768 rollout / 1024 = 32 minibatches per epoch
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,        # slightly higher than default — swarm coordination
                                   # benefits from diverse exploration early in training
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        policy_kwargs=dict(net_arch=[256, 256]),  # 128x128 too small for swarm
                                                    # coordination nonlinearities
        verbose=1,

    )

    model.learn(
        total_timesteps=timesteps,
        callback=[checkpoint_cb, eval_cb, swarm_cb],
        tb_log_name=run_name,
        reset_num_timesteps=True,
    )

    final_path = os.path.join(run_model_dir, "final_model")
    model.save(final_path)
    print(f"\nModel saved to: {final_path}")

    train_env.close()
    eval_env.close()

    return model, final_path


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drone swarm PPO agent")
    parser.add_argument("--timesteps",     type=int,  default=500_000)
    parser.add_argument("--n_obstacles",   type=int,  default=3)
    parser.add_argument("--no_wall_slide", action="store_true")
    parser.add_argument("--n_envs",        type=int,  default=4)
    parser.add_argument("--seed",          type=int,  default=0)
    parser.add_argument("--run_name",      type=str,  default=None)
    args = parser.parse_args()

    train(
        timesteps=args.timesteps,
        n_obstacles=args.n_obstacles,
        wall_sliding=not args.no_wall_slide,
        n_envs=args.n_envs,
        seed=args.seed,
        run_name=args.run_name,
    )
