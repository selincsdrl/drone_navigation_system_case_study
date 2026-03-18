# TESTING.md — Test and Validation

---

## Overview

The system was tested under two categories of controlled configurations: standard test configurations that map to the core requirements of the case study, and wall sliding specific configurations designed to demonstrate the effect of wall sliding on navigation behavior. All configurations use fixed obstacle positions and fixed start/target coordinates for full reproducibility.

---

## Part 1 — Standard Test Configurations

### Category 1: Baseline

**`baseline_no_obstacles`**

No obstacles anywhere. Start at (15, 15), target at (85, 85). This is the sanity check. If the swarm cannot reach the target with a completely clear path, the reward function or observation design is fundamentally broken. All subsequent test results are only meaningful if this passes at 100%.

---

### Category 2: Single Obstacle

**`single_direct_path`**

One obstacle at (50, 50), directly on the diagonal path between start and target. The swarm must detect the obstacle and navigate around it. This is the most fundamental avoidance test, as the obstacle cannot be ignored. Tests whether the agent can deviate from the straight-line path when required.

**`single_off_path`**

One obstacle at (30, 70), placed off the direct diagonal path. The obstacle does not block the optimal route. This tests whether the agent avoids unnecessary detours. A well-trained agent should reach the target at roughly the same speed as the baseline. High collision rate on this config indicates the agent is reacting to obstacles it could safely ignore.

**`single_near_target`**

One obstacle at (72, 72), placed close to the target at (85, 85). The swarm must navigate the final approach carefully. This is one of the harder single-obstacle configurations because the proximity penalty near the target creates an equilibrium where the agent slows down and may freeze before crossing the arrival threshold.

---

### Category 3: Two Obstacles

**`two_scattered`**

Two obstacles at (35, 55) and (65, 40), placed off the direct path on opposite sides. Neither obstacle blocks the diagonal route directly. Tests whether the agent can navigate between scattered obstacles without unnecessary detours or collisions.

**`two_corridor`**

Two obstacles at (50, 60) and (50, 40), forming a vertical barrier across the direct path with a gap in the middle. The swarm must either navigate through the gap or detour around the entire barrier. This is a harder avoidance test than `single_direct_path` because the obstacle arrangement requires more deliberate path selection.

---

### Category 4: Three Obstacles

**`three_scattered`**

Three obstacles at (35, 45), (60, 55), and (50, 25), scattered across the grid. Multiple independent blocking points create a more complex navigation problem. The swarm cannot plan a single detour and must react to each obstacle independently.

**`three_clustered`**

Three obstacles at (50, 50), (58, 50), and (54, 57), grouped tightly together near the center of the direct path. The cluster acts as a single large obstacle and the swarm must navigate around the entire group. This configuration previously caused the agent to freeze in front of the cluster and is included specifically because it was a failure mode during development.

---

### Category 5: Adversarial

**`adversarial_near_start`**

One obstacle at (28, 22), placed near the starting position. The formation spawns around (15, 15) with offsets of ±5, placing one drone at approximately (20, 20). The obstacle at (28, 22) is close enough to trigger the safety radius immediately. This tests immediate reaction behavior, as the agent must avoid an obstacle before it has time to build up speed toward the goal. The original version of this config placed the obstacle at (22, 22), which caused immediate collision at step 1 regardless of policy due to spawn geometry overlap. The obstacle was moved to (28, 22) to test genuine immediate-reaction behavior.

**`adversarial_gauntlet`**

Three obstacles at (35, 35), (50, 50), and (65, 65), placed directly on the diagonal path at evenly spaced intervals. This is the maximum avoidance test, as every obstacle is on the direct path and the swarm must navigate around all three in sequence. Success on this configuration indicates the agent can chain multiple avoidance maneuvers.

---

## Part 2 — Wall Sliding Test Configurations

These configurations are specifically designed to force the swarm near grid boundaries, making wall contact unavoidable on the optimal path. Wall sliding behavior is most visible when the swarm must navigate along a wall to reach a corner target, or when obstacles redirect the swarm into a boundary.

---

**`wall_slide_direct`**

Start at (15, 50), target at (85, 15). Two obstacles at (40, 25) and (60, 25) sit above the direct horizontal path, pushing the swarm downward toward the bottom wall. This is the clearest wall sliding demonstration. The swarm must navigate along the bottom wall to reach the target. With wall sliding on, the swarm preserves tangential velocity along the wall and continues toward the target. With wall sliding off, hitting the wall zeroes all velocity and the swarm stalls.

**`wall_corner_target`**

Start at (15, 50), target at (90, 90). Two obstacles at (50, 70) and (60, 50) block the diagonal approach, forcing the swarm to navigate via the top or right wall. The corner target means the final approach must run along a wall, making wall contact unavoidable.

**`wall_channel_horizontal`**

Start at (15, 15), target at (85, 85). Three obstacles at (30, 60), (50, 65), and (70, 60) form a horizontal barrier across the upper portion of the grid. The most efficient path runs above the barrier near the top wall. Tests whether the swarm can navigate along the top boundary.

**`wall_channel_vertical`**

Start at (15, 15), target at (85, 85). Three obstacles at (60, 30), (65, 50), and (60, 70) form a vertical barrier on the right side of the grid. The most efficient path runs to the right of the barrier near the right wall. Same principle as `wall_channel_horizontal` but rotated 90 degrees.

**`dense_center_wall_target`**

Start at (10, 50), target at (90, 50). Four obstacles at (40, 40), (40, 60), (55, 35), and (55, 65) block the center in a diamond pattern, making a direct horizontal path impossible. The swarm must route either above all obstacles near the top wall or below all obstacles near the bottom wall for a significant portion of the journey. This is the most demanding wall sliding configuration, as wall contact is unavoidable and sustained rather than brief.
