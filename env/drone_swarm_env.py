"""
Drone Swarm Environment
-----------------------
Custom PettingZoo ParallelEnv for 4-drone swarm navigation.

Design decisions documented in DEVLOG.md:
- Decentralized execution, shared PPO policy (DTDE + parameter sharing)
- Soft formation constraint via reward shaping
- Dynamic safety radius based on momentum model
- Local observations with minimal global signals (target, formation vector)
- Drone-drone hard collision detection (episode terminates on overlap)
"""

import numpy as np
import pygame
from gymnasium import spaces
from pettingzoo import ParallelEnv

# ── Constants ────────────────────────────────────────────────────────────────

GRID_SIZE        = 100.0
N_DRONES         = 4
FORMATION_OFFSET = 5.0
DRONE_RADIUS     = 1.5
OBSTACLE_RADIUS  = 4.0
SENSOR_RADIUS    = 30.0
N_OBS_OBSTACLES  = 3

# Physics
V_MAX  = 2.0
BETA   = 0.9    # momentum coefficient
A_MAX  = 1.0

# Safety radius
# Physically grounded: stopping_distance = v / (1 - beta)
# dynamic_safety_radius = BASE_SAFETY_R + min(SAFETY_K * speed, MAX_EXTRA_R)
BASE_SAFETY_R = 12.0
AGENT_SAFETY_R = 4.0
SAFETY_K      = 1.0
MAX_EXTRA_R   = 8.0


# Reward weights
W_GOAL       = 0.5
W_FORMATION  = 0.05
W_OBSTACLE   = 3.0
W_AGENT      = 0.3
W_TIME       = 0.001
W_SURVIVE    = 0.1    # small reward per step survived — gives gradient signal
                       # even in collision episodes (survive longer = better)
R_GOAL_BONUS = 25
R_COLLISION  = -15.0

ARRIVAL_THRESH = 8

# Formation offsets from swarm center (square formation)
FORMATION_OFFSETS = np.array([
    [ FORMATION_OFFSET,  FORMATION_OFFSET],  # drone_0: top-right
    [-FORMATION_OFFSET,  FORMATION_OFFSET],  # drone_1: top-left
    [ FORMATION_OFFSET, -FORMATION_OFFSET],  # drone_2: bottom-right
    [-FORMATION_OFFSET, -FORMATION_OFFSET],  # drone_3: bottom-left
])


def make_env(n_obstacles=3, wall_sliding=True, seed=None, config=None, render_mode=None):
    """
    Factory function. Use this instead of instantiating directly.
    config: dict with optional keys 'obstacles', 'target', 'drone_start'
            for reproducible test configurations.
    """
    return DroneSwarmEnv(
        n_obstacles=n_obstacles,
        wall_sliding=wall_sliding,
        seed=seed,
        config=config,
        render_mode=render_mode,
    )


class DroneSwarmEnv(ParallelEnv):
    """
    4-drone swarm navigating to a target while avoiding obstacles.

    Observation per drone (26 dims):
        [0:2]   own position (normalized to [-1,1])
        [2:4]   own velocity (normalized)
        [4:6]   vector to target (relative, normalized)
        [6:8]   vector to ideal formation position (relative, normalized)
        [8:17]  3 nearest obstacles: (dx, dy, dist) — 0 if outside sensor radius
        [17:26] 3 teammates: (dx, dy, dist) — 0 if outside sensor radius

    Action per drone (2 dims):
        [ax, ay] in [-1, 1] — acceleration
    """

    metadata = {"render_modes": ["human", "rgb_array"], "name": "drone_swarm_v0"}

    def __init__(self, n_obstacles=3, wall_sliding=True, seed=None, config=None, render_mode=None):
        super().__init__()

        self.n_obstacles  = n_obstacles
        self.wall_sliding = wall_sliding
        self.config       = config
        self.rng          = np.random.default_rng(seed)
        self.render_mode  = render_mode

        self.possible_agents   = [f"drone_{i}" for i in range(N_DRONES)]
        self.agent_name_to_idx = {a: i for i, a in enumerate(self.possible_agents)}

        # Observation bounds reflect actual feature ranges.
        # Vector features (position, velocity, relative vectors) → [-1, 1]
        # Distance features → [0, 1] (always non-negative)
        obs_dim = 8 + N_OBS_OBSTACLES * 3 + (N_DRONES - 1) * 3  # 26
        low  = np.full(obs_dim, -1.0, dtype=np.float32)
        high = np.full(obs_dim,  1.0, dtype=np.float32)
        for k in range(N_OBS_OBSTACLES):
            low[8 + k*3 + 2] = 0.0                               # obstacle dist slots
        for k in range(N_DRONES - 1):
            low[8 + N_OBS_OBSTACLES*3 + k*3 + 2] = 0.0          # teammate dist slots
        self.observation_spaces = {
            a: spaces.Box(low=low, high=high, dtype=np.float32)
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            for a in self.possible_agents
        }

        self.screen    = None
        self.clock     = None
        self.cell_size = 7

        self.positions  = None
        self.velocities = None
        self.obstacles  = None
        self.target     = None
        self.step_count = 0
        self.agents     = []

    # ── PettingZoo interface ──────────────────────────────────────────────────

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.agents     = self.possible_agents[:]
        self.step_count = 0

        if self.config is not None:
            start          = np.array(self.config.get("drone_start", [15.0, 15.0]))
            self.target    = np.array(self.config.get("target",      [85.0, 85.0]))
            self.obstacles = np.array(self.config.get("obstacles",   [])).reshape(-1, 2)
        else:
            start          = self.rng.uniform(10, 25, size=2)
            self.target    = self.rng.uniform(75, 90, size=2)
            self.obstacles = self._place_obstacles(start, self.target)

        self.positions  = start + FORMATION_OFFSETS
        self.velocities = np.zeros((N_DRONES, 2))
        self._prev_swarm_dist = np.linalg.norm(self._swarm_center() - self.target)

        observations = {a: self._observe(i) for i, a in enumerate(self.possible_agents)}
        infos        = {a: {} for a in self.possible_agents}
        return observations, infos

    def step(self, actions):
        # ── 1. Physics ────────────────────────────────────────────────────────
        for agent in self.agents:
            i = self.agent_name_to_idx[agent]
            a = np.clip(actions[agent], -A_MAX, A_MAX)
            self.velocities[i] = np.clip(
                BETA * self.velocities[i] + a, -V_MAX, V_MAX
            )
            new_pos = self.positions[i] + self.velocities[i]
            self.positions[i], self.velocities[i] = self._apply_bounds(
                new_pos, self.velocities[i]
            )

        self.step_count += 1

        # ── 2. Rewards and terminations ───────────────────────────────────────
        rewards, terminations, truncations, infos = self._compute_step_results()

        # ── 3. Observations ───────────────────────────────────────────────────
        # Remove terminated agents BEFORE computing observations.
        # PettingZoo contract: observations must only be returned for active agents.
        self.agents = [a for a in self.agents if not terminations[a]]

        observations = {
            a: self._observe(self.agent_name_to_idx[a])
            for a in self.agents
        }

        return observations, rewards, terminations, truncations, infos

    # ── Physics ───────────────────────────────────────────────────────────────

    def _apply_bounds(self, pos, vel):
        """
        Clamp to grid. Wall sliding: zero perpendicular vel, keep tangential.
        Without wall sliding: zero all velocity on wall contact.
        """
        new_pos = pos.copy()
        new_vel = vel.copy()
        for axis in range(2):
            if new_pos[axis] < 0:
                new_pos[axis] = 0
                if self.wall_sliding:
                    new_vel[axis] = 0
                else:
                    new_vel = np.zeros(2)
            elif new_pos[axis] > GRID_SIZE:
                new_pos[axis] = GRID_SIZE
                if self.wall_sliding:
                    new_vel[axis] = 0
                else:
                    new_vel = np.zeros(2)
        return new_pos, new_vel

    def _swarm_center(self):
        return self.positions.mean(axis=0)

    def _dynamic_safety_radius(self, drone_idx):
        """
        Dynamic safety radius: BASE_SAFETY_R + min(SAFETY_K * speed, MAX_EXTRA_R)

        Motivated by physics stopping distance: v / (1 - beta), which with
        beta=0.9 gives stopping_dist = 10 * v — too large for practical navigation.
        SAFETY_K and MAX_EXTRA_R are pragmatic caps that preserve speed-proportional
        behavior without making the warning zone so large it prevents navigation
        in obstacle-dense areas.
        """
        speed = np.linalg.norm(self.velocities[drone_idx])
        extra = min(SAFETY_K * speed, MAX_EXTRA_R)
        return BASE_SAFETY_R + extra

    # ── Reward & termination ──────────────────────────────────────────────────

    def _compute_step_results(self):
        # PettingZoo contract: dicts must only contain currently active agents.
        # possible_agents is the full static list — self.agents is the live list.
        rewards      = {a: 0.0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations  = {a: False for a in self.agents}
        infos        = {a: {} for a in self.agents}

        center    = self._swarm_center()
        curr_dist = np.linalg.norm(center - self.target)

        # Goal progress — shared reward, positive when swarm moves closer
        r_goal = W_GOAL * (self._prev_swarm_dist - curr_dist)
        self._prev_swarm_dist = curr_dist

        # Goal reached
        if curr_dist < ARRIVAL_THRESH:
            for a in self.agents:
                rewards[a]     += R_GOAL_BONUS
                terminations[a] = True
            infos = {a: {"success": True} for a in self.agents}
            return rewards, terminations, truncations, infos

        # Per-drone rewards
        # Global collision flag — avoids double-counting when multiple drones
        # detect collision in the same step. Only the first colliding drone
        # receives R_COLLISION penalty. All drones are terminated after the loop.
        global_collision  = False
        colliding_agent   = None

        for agent in self.agents:
            i = self.agent_name_to_idx[agent]
            r = r_goal

            # Formation penalty
            # Center excludes self — avoids circular dependency where the drone's
            # own deviation shifts the center, which shifts the target, masking error.
            center_excl = (self.positions.sum(axis=0) - self.positions[i]) / (N_DRONES - 1)
            ideal_pos   = center_excl + FORMATION_OFFSETS[i]
            form_dev    = np.linalg.norm(self.positions[i] - ideal_pos)
            r          -= W_FORMATION * form_dev

            # Time penalty — prevents aimless wandering
            r -= W_TIME

            # Survival reward — small positive signal per step alive.
            # Creates gradient even in collision episodes:
            #   survive 5 steps then crash:  5×0.1 - 15 = -14.5
            #   survive 50 steps then crash: 50×0.1 - 15 = -10.0
            #   reach goal in 150 steps:     150×0.1 + 25 = +40.0
            # Without this, all collision episodes return exactly -15
            # regardless of behavior — flat landscape, no gradient.
            r += W_SURVIVE

            # Obstacle proximity + hard collision
            safety_r       = self._dynamic_safety_radius(i)
            drone_collision = False
            for obs in self.obstacles:
                d      = np.linalg.norm(self.positions[i] - obs)
                hard_r = DRONE_RADIUS + OBSTACLE_RADIUS
                if d < hard_r:
                    drone_collision = True
                elif d < safety_r:
                    r -= W_OBSTACLE * (safety_r - d)

            # Inter-agent proximity + hard collision
            # agent_safety uses dynamic radius of both drones — physically consistent
            # with obstacle avoidance. Fast-moving drones need larger separation.
            # Penalty scaled by 0.5 — each pair is processed twice (once per drone)
            # so effective combined weight per pair = 2 * 0.5 * W_AGENT = W_AGENT.
            # This makes W_AGENT directly interpretable as the per-pair weight.
            for j in range(N_DRONES):
                if j == i:
                    continue
                d            = np.linalg.norm(self.positions[i] - self.positions[j])
                hard_agent_r = DRONE_RADIUS * 2
                """agent_safety = max(
                    self._dynamic_safety_radius(i),
                    self._dynamic_safety_radius(j)
                )"""
                agent_safety = AGENT_SAFETY_R  # fixed, independent of obstacle safety radius
                if d < hard_agent_r:
                    drone_collision = True
                elif d < agent_safety:
                    r -= 0.5 * W_AGENT * (agent_safety - d)

            # Apply collision penalty only to the colliding drone, then break.
            # Breaking immediately ensures no further drones accumulate proximity
            # penalties after collision — rewards are deterministic regardless
            # of agent iteration order.
            if drone_collision and not global_collision:
                global_collision = True
                colliding_agent  = agent
                r               += R_COLLISION
                infos[agent]     = {"collision": True}
                rewards[agent]   = float(r)
                break

            rewards[agent] = float(r)

        # Terminate all agents if any collision occurred.
        # IMPORTANT: override ALL rewards to R_COLLISION on collision.
        # Without this, agents earn goal progress reward before crashing,
        # making "rush and crash" a profitable strategy that never converges.
        # Overriding ensures collision is always the worst possible outcome
        # regardless of how much goal progress was earned this step.
        if global_collision:
            for a in self.agents:
                rewards[a]      = R_COLLISION
                terminations[a] = True

        # Truncation
        if self.step_count >= 1000:
            for a in self.agents:
                truncations[a] = True

        return rewards, terminations, truncations, infos

    # ── Observation ───────────────────────────────────────────────────────────

    def _observe(self, drone_idx):
        pos    = self.positions[drone_idx]
        vel    = self.velocities[drone_idx]
        center = self._swarm_center()

        # Normalization helpers
        # norm_pos/norm_vec/norm_dist use GRID_SIZE for global signals (position,
        # target, formation) since those can span the full grid.
        # norm_sensor_vec/norm_sensor_dist use SENSOR_RADIUS for local sensor
        # signals (obstacles, teammates) since those are bounded by sensor range.
        # Using GRID_SIZE for sensor signals would compress values into [0, 0.3],
        # wasting 70% of the observation range.
        def norm_pos(p):         return (p / GRID_SIZE) * 2 - 1
        def norm_vec(v):         return np.clip(v / GRID_SIZE, -1, 1)
        def norm_vel(v):         return np.clip(v / V_MAX, -1, 1)
        def norm_sensor_vec(v):  return np.clip(v / SENSOR_RADIUS, -1, 1)
        def norm_sensor_dist(d): return np.clip(d / SENSOR_RADIUS, 0, 1)

        own_pos = norm_pos(pos)
        own_vel = norm_vel(vel)

        # Vector to target — always visible (GPS), spans full grid
        vec_target = norm_vec(self.target - pos)

        # Vector to ideal formation position — spans full grid
        # Center excludes self — consistent with reward formulation.
        # Justified as minimal broadcast: each drone shares its position,
        # allowing peers to compute the center excluding themselves.
        center_excl   = (self.positions.sum(axis=0) - pos) / (N_DRONES - 1)
        ideal_pos     = center_excl + FORMATION_OFFSETS[drone_idx]
        vec_formation = norm_vec(ideal_pos - pos)

        # N nearest obstacles within sensor radius — padded with zeros
        # Normalized by SENSOR_RADIUS: dist ∈ [0, SENSOR_RADIUS] → [0, 1]
        obs_features = np.zeros(N_OBS_OBSTACLES * 3)
        if len(self.obstacles) > 0:
            dists   = np.linalg.norm(self.obstacles - pos, axis=1)
            visible = dists < SENSOR_RADIUS
            vis_obs = self.obstacles[visible]
            vis_d   = dists[visible]
            order   = np.argsort(vis_d)[:N_OBS_OBSTACLES]
            for k, idx in enumerate(order):
                dx = norm_sensor_vec(vis_obs[idx] - pos)
                obs_features[k*3:k*3+2] = dx
                obs_features[k*3+2]     = norm_sensor_dist(vis_d[idx])

        # 3 teammates sorted by distance — consistent with obstacle ordering.
        # Filter by sensor radius BEFORE sorting — avoids leaking position
        # information about invisible teammates through slot ordering.
        # (Sorting all then filtering would let the policy infer hidden
        # teammate distances from which slots are empty.)
        teammate_indices  = [j for j in range(N_DRONES) if j != drone_idx]
        visible_teammates = sorted([
            (np.linalg.norm(self.positions[j] - pos), j)
            for j in teammate_indices
            if np.linalg.norm(self.positions[j] - pos) < SENSOR_RADIUS
        ])

        teammate_features = np.zeros((N_DRONES - 1) * 3)
        for t_idx, (d, j) in enumerate(visible_teammates):
            dx = norm_sensor_vec(self.positions[j] - pos)
            teammate_features[t_idx*3:t_idx*3+2] = dx
            teammate_features[t_idx*3+2]          = norm_sensor_dist(d)

        return np.concatenate([
            own_pos,           # 2
            own_vel,           # 2
            vec_target,        # 2
            vec_formation,     # 2
            obs_features,      # 9
            teammate_features, # 9
        ]).astype(np.float32)  # total: 26

    # ── Obstacle placement ────────────────────────────────────────────────────

    def _place_obstacles(self, start, target):
        """
        Place obstacles with clearance from:
        - All four formation spawn positions (not just swarm center)
        - Target arrival zone
        - Other obstacles
        Checking only start center would allow obstacles to overlap
        formation corner drones at start + FORMATION_OFFSETS.
        """
        formation_positions = start + FORMATION_OFFSETS  # (4, 2)
        obstacles = []
        attempts  = 0
        while len(obstacles) < self.n_obstacles and attempts < 1000:
            pos = self.rng.uniform(10, GRID_SIZE - 10, size=2)
            # Check clearance from every formation spawn position
            too_close_formation = any(
                np.linalg.norm(pos - fp) < OBSTACLE_RADIUS + DRONE_RADIUS + 2.0
                for fp in formation_positions
            )
            too_close_target = np.linalg.norm(pos - target) < 15
            too_close_others = any(
                np.linalg.norm(pos - o) < OBSTACLE_RADIUS * 3
                for o in obstacles
            )
            if too_close_formation or too_close_target or too_close_others:
                attempts += 1
                continue
            obstacles.append(pos)
            attempts += 1
        return np.array(obstacles).reshape(-1, 2)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self):
        if self.screen is None:
            pygame.init()
            size = int(GRID_SIZE * self.cell_size)
            self.screen = pygame.display.set_mode((size, size))
            pygame.display.set_caption("Drone Swarm")
            self.clock = pygame.time.Clock()

        self.screen.fill((15, 15, 25))

        def w2s(p):
            return (int(p[0] * self.cell_size),
                    int((GRID_SIZE - p[1]) * self.cell_size))

        for obs in self.obstacles:
            pygame.draw.circle(self.screen, (180, 60, 60),
                               w2s(obs), int(OBSTACLE_RADIUS * self.cell_size))

        pygame.draw.circle(self.screen, (60, 200, 60),
                           w2s(self.target), int(ARRIVAL_THRESH * self.cell_size), 2)
        pygame.draw.circle(self.screen, (60, 200, 60), w2s(self.target), 5)

        # Only draw active drones — terminated drones are removed from self.agents
        active_indices = {self.agent_name_to_idx[a] for a in self.agents}

        # Formation lines — only between active drones
        pts = [w2s(self.positions[i]) for i in range(N_DRONES)]
        for a, b in [(0, 1), (1, 3), (3, 2), (2, 0)]:
            if a in active_indices and b in active_indices:
                pygame.draw.line(self.screen, (50, 80, 120), pts[a], pts[b], 1)

        colors = [(100, 180, 255), (100, 220, 180), (255, 180, 100), (200, 100, 255)]
        for i in range(N_DRONES):
            if i not in active_indices:
                continue
            sp = w2s(self.positions[i])
            sr = self._dynamic_safety_radius(i)
            pygame.draw.circle(self.screen, (80, 80, 100),
                               sp, int(sr * self.cell_size), 1)
            pygame.draw.circle(self.screen, colors[i],
                               sp, int(DRONE_RADIUS * self.cell_size))
            vel_end = self.positions[i] + self.velocities[i] * 3
            pygame.draw.line(self.screen, colors[i], sp, w2s(vel_end), 2)

        pygame.draw.circle(self.screen, (255, 255, 100),
                           w2s(self._swarm_center()), 3)

        font = pygame.font.SysFont("monospace", 14)
        dist = np.linalg.norm(self._swarm_center() - self.target)
        self.screen.blit(
            font.render(f"Step: {self.step_count}  Dist: {dist:.1f}",
                        True, (200, 200, 200)), (5, 5)
        )

        pygame.display.flip()
        self.clock.tick(30)

        return pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
