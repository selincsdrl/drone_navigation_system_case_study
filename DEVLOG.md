# DEVLOG — Drone Swarm Navigation System

---

## 1 — Centralized vs. Multi-Agent

My first instinct was to use a centralized approach and treat the swarm as a single agent controlling the swarm center, with drones placed at fixed offsets from it. This would collapse the action space to 2D (just move the center) and eliminate multi-agent complexity entirely.

However I identified a fundamental flaw in this approach: the case study requires random obstacle placement. In a centralized rigid formation design, the swarm has a fixed physical footprint of approximately 10×10 units. If obstacles are dense enough, there may be no valid path for the entire rigid footprint and the configuration becomes physically unsolvable. A centralized controller has no mechanism to handle this because it treats the swarm as a point mass with a fixed shape.

This led me to decentralized MARL where formation is a soft constraint enforced through reward shaping rather than a hard geometric rule. Each drone acts as an independent agent penalized for deviating from its formation slot, but not prohibited from doing so. In tight spaces, drones can naturally deform the formation to navigate through, then reform afterward. This makes any obstacle configuration navigable in principle.

---

## 2 — Algorithm Selection

I considered full MARL approaches, specifically MADDPG and MAPPO, but both were eliminated. MADDPG is notoriously unstable and requires careful hyperparameter tuning that is impractical. MAPPO implements proper CTDE (Centralized Training, Decentralized Execution) with a centralized critic, which correctly addresses non-stationarity, but has limited library support and requires more engineering time.

The chosen approach is PPO with parameter sharing. Each drone receives its own local observation and acts independently, but all drones share a single policy network. Training uses standard PPO where each agent is treated as a separate environment instance. This is technically DTDE (Decentralized Training, Decentralized Execution) rather than true MARL, but it is empirically effective for cooperative homogeneous agents sharing a common goal. Non-stationarity is partially mitigated by parameter sharing such that all agents update together, reducing the instability that arises in competitive settings.

The limitation of this choice: the policy has no explicit coordination mechanism beyond the shared reward signal. Drones cannot communicate intentions. Formation maintenance relies entirely on each drone independently minimizing its formation deviation reward. This works in open navigation but breaks down in dense obstacle configurations where individual drones receive conflicting signals.

What I would do differently: With more time, MAPPO with a centralized critic would be the principled next step. The centralized critic would give the value function access to all drone positions during training, producing better-coordinated behavior without sacrificing decentralized execution at test time.

---

## 3 — Implementation Considerations

Custom PettingZoo ParallelEnv. PettingZoo is an interface standard that defines reset(), step(), observe(), and agent management contracts. Writing a custom PettingZoo environment means implementing the RL logic (physics, rewards, observations) inside a well-defined framework. The SuperSuit compatibility and SB3 integration come for free by following the interface.

This choice maximizes clarity such that the environment code directly expresses the design decisions rather than working around an existing system's assumptions. Anyone reading the code sees exactly what the state space, action space, physics model, and reward function are without needing to understand a third-party codebase.

---

## 4 — Observation Design

**Decision: 26-dimensional local observation with minimal global signals**

The core design question was: what does each drone need to observe to solve its part of the problem? I approached this by listing everything available in the environment, then reasoning about what should and should not be included.

**Global vs local observation:**

A fully global observation where every drone sees everything is the simplest approach and would make learning easier. But it breaks the decentralization assumption. I chose a hybrid: local sensing for obstacles and teammates (bounded by SENSOR_RADIUS = 30), with a small set of always-visible global signals justified by realistic sensor assumptions.

**Always-visible signals (global):**

- Own position and velocity: justified as GPS and IMU.
- Vector to target: justified as GPS. The swarm has a known destination.
- Vector to ideal formation position: requires knowing the swarm center, which requires all drone positions. Justified as minimal broadcast communication: each drone shares only its position, allowing peers to compute the center excluding themselves. This is realistic for real drone swarms which use low-bandwidth radio for basic coordination.

**Local sensor signals:**

- 3 nearest obstacles: sorted by distance, padded with zeros if fewer than 3 visible. Normalized by SENSOR_RADIUS.
- 3 teammates: filtered to sensor radius first, then sorted by distance. Filtering before sorting is important: sorting all teammates including invisible ones and then filtering leaks ordering information. The policy could infer a hidden teammate's approximate distance from which slot is empty.

**Key design decisions and their justifications:**

Relative vectors not absolute coordinates: Everything is expressed as (dx, dy) relative to the drone's own position. This makes the observation translation-invariant. The agent learns geometry rather than coordinates. A drone learns "obstacle is 5 units ahead" rather than "obstacle is at coordinate (47, 23)", which generalizes across different spawn positions.

Self-excluded swarm center for formation vector: The ideal formation position is computed from the mean of the other three drones, not all four. Including self in the center calculation creates a circular dependency. The drone's own deviation shifts the center, which shifts the target, which partially masks the deviation. Self-exclusion gives a stable external reference independent of the drone's own position.

Separate normalization for sensor vs global signals: Global signals (position, target, formation) are normalized by GRID_SIZE since they can span the full grid. Sensor signals (obstacle and teammate distances and vectors) are normalized by SENSOR_RADIUS since they are bounded by sensor range.

**What this observation enables and what it does not:**

The observation gives the agent enough information to navigate toward the target, maintain formation, and react to nearby obstacles. What it does not provide is any signal about what lies beyond the sensor radius. The agent cannot see whether the path ahead is clear or blocked until an obstacle enters the 30-unit sensor range. At V_MAX = 2.0 with momentum β = 0.9, stopping distance is approximately v / (1 - β) = 20 units at max speed. This means the agent has roughly 5 units of margin between when it first detects an obstacle and when it can no longer stop, tight but workable for obstacles that are not directly on the path. For direct-path obstacles this margin is insufficient for the agent to plan a detour, which became the primary unresolved failure mode.

---

## 5 — Reward Design and Safety Radius Calculation

**Initial Reward Function**

The reward function was designed around six components balancing the three competing objectives which are goal navigation, obstacle avoidance, and formation maintenance:

```
r = r_goal        # dense, shared — goal progress every step
  - W_FORMATION   # dense, per-drone — formation deviation penalty
  - W_TIME        # dense, per-drone — time penalty
  - W_OBSTACLE    # dense, per-drone — obstacle proximity penalty
  - W_AGENT       # dense, per-drone — inter-agent proximity penalty
  + R_GOAL_BONUS  # sparse, shared — success bonus
  + R_COLLISION   # sparse — collision penalty
```

The design philosophy: dense rewards provide gradient signal at every timestep, sparse rewards define terminal outcomes. Goal progress is shared across all drones because the swarm has a single collective goal. Formation, obstacle, and agent penalties are per-drone because each drone is individually responsible for its own behavior.

**Safety Radius Calculation**

The obstacle proximity penalty activates when a drone enters the safety radius around an obstacle. The safety radius is dynamic such that it scales with the drone's current speed:

```
dynamic_safety_radius = BASE_SAFETY_R + min(SAFETY_K × speed, MAX_EXTRA_R)
```

The motivation comes from the physics of the momentum model. With momentum coefficient β=0.9, the theoretical stopping distance at speed v is:

```
stopping_distance = v / (1 - β) = v / 0.1 = 10 × v
```

At V_MAX=2.0 this gives a stopping distance of 20 units. The safety radius ideally should be at least this large to give the agent time to decelerate before reaching the collision boundary. However a 20-unit safety radius makes navigation impractical in any environment with more than one obstacle. SAFETY_K and MAX_EXTRA_R are pragmatic caps that preserve the speed-proportional behavior while keeping the warning zone navigable.

The same dynamic safety radius formula was initially applied to inter-agent proximity detection as well using max(dynamic_safety_radius(i), dynamic_safety_radius(j)) between any two drones. The rationale was physical consistency: a fast-moving drone needs more separation from a teammate just as it needs more separation from an obstacle.

---

## 6 — Implementation

With the core design decisions settled, the next step was implementation. The environment was written as a custom PettingZoo ParallelEnv, the training pipeline was built around PPO with SuperSuit vectorization, and basic sanity checks confirmed the observation shape, reward magnitudes, and physics behavior were correct.

A code review pass identified several bugs before any meaningful training was attempted: PettingZoo contract violations (observations returned for terminated agents, reward dictionaries including inactive agents), reward inconsistencies (double-counting collision termination across agents, iteration-order-dependent penalties), observation normalization errors (sensor signals normalized by GRID_SIZE instead of SENSOR_RADIUS), formation target self-influence bias, and teammate observation ordering leaking hidden agent information. These were fixed before the first training run.

---

## 7 — Experiments

**Initial Weights**

First training run with initial weights. Training success rate reached 80% with 12% collision rate. However running the controlled test suite revealed the agent only passed half the configurations, obstacles off the direct path were handled correctly, obstacles on the direct path caused consistent collisions. The training curve showed a flat reward landscape.

**Increased R_GOAL_BONUS to 25**

To give the model a stronger gradient signal between successful and unsuccessful episodes, R_GOAL_BONUS was increased from 10 to 25. This backfired, success rate dropped to 64% and new failure modes appeared. The swarm stopped colliding as frequently but began freezing near the target in some configurations, unable to close the final distance. In three_clustered, the swarm approached the obstacle group and froze completely, unable to navigate around it. The stronger goal bonus made the agent more cautious but also more hesitant.

**Increased W_GOAL to 0.8**

Increased W_GOAL to 0.8 to strengthen the goal-seeking gradient further. Collision rate increased to 28%, the stronger goal signal was making the agent rush again. The training curve remained flat. The three_clustered freeze persisted. The pattern remained consistent: obstacles off the direct path: success, obstacles on the direct path: collision or freeze. No weight combination resolved this because the underlying issue was structural, not a matter of balance.

**Survival Reward + Large Safety Radius**

Two structural changes were introduced simultaneously. First, a survival reward W_SURVIVE=0.1 per step was added to create gradient signal even in collision episodes such that surviving 50 steps before crashing should be measurably better than surviving 5 steps, giving the policy something to optimize even when most episodes end in collision. Second, BASE_SAFETY_R was increased from 3.0 to 12.0. The reasoning: at V_MAX=2.0 with β=0.9, stopping distance is approximately 20 units. A safety radius of 3.0 gives the agent only 1-2 steps to react after detecting an obstacle — physically insufficient to change direction. A radius of 12.0 gives the agent a warning zone large enough to actually decelerate and steer.

This run failed completely. Success rate dropped to 0%, collision rate reached 100%, episodes terminated in 3 steps. Observation: agents were colliding with each other from the very first step and formation was collapsing.

The cause: BASE_SAFETY_R=12.0 was being applied to inter-agent proximity detection as well. The minimum formation spacing between diagonal drones is approximately 7 units. With a safety radius of 12.0, every drone was inside every other drone's warning zone from spawn, accumulating massive W_AGENT penalties at every step. The agent learned that crashing immediately at step 1 returns R_COLLISION=-15 which is better than surviving and accumulating unbounded inter-agent penalties indefinitely. Immediate collision became the optimal strategy.

**Fix: Decouple Obstacle and Inter-Agent Safety Radius**

The fix was to introduce a separate fixed constant for inter-agent proximity:

```python
BASE_SAFETY_R  = 12.0  # obstacle warning zone — large for early detection
AGENT_SAFETY_R = 4.0   # inter-agent warning zone — must be < formation spacing
```

AGENT_SAFETY_R = 4.0 is smaller than the minimum formation spacing of ~7 units, so drones in correct formation positions are never inside each other's warning zones. Obstacle detection retains the large radius for early avoidance signal. This decoupling was not in the original design, it emerged directly from diagnosing this failure.

After this fix: success rate 28%, collision rate 64%. The agent was now escaping obstacles in some configurations but failing to reach the target. A new failure mode appeared. The swarm would navigate around obstacles correctly, approach the target, then stall near a wall, unable to close the final distance.

**Fix: Increased ARRIVAL_THRESH to 8.0**

Analysis showed the swarm was approaching the target from an angle after navigating around obstacles, with the swarm center orbiting just outside the ARRIVAL_THRESH=5.0 boundary without ever crossing it. The fix was straightforward: increase the acceptance zone. A larger arrival threshold catches angled approaches and partially resolves the equilibrium problem where obstacle proximity penalty cancels goal progress reward in the final approach.

```python
ARRIVAL_THRESH = 8.0  # up from 5.0
```

Result: success rate 72%, collision rate 28%. The agent now passes most test configurations. Remaining failures fall into two categories: one configuration where formation breaks and inter-drone collision occurs in the final approach, and one where the agent freezes when an obstacle is directly on the path to the goal.

**Additional Experiments — Further Tuning**

Several additional training runs were conducted to investigate whether further weight adjustments could improve on the 72% success / 28% collision result.

Increasing `W_OBSTACLE` from 3.0 to 5.0 was tested to make obstacle avoidance more aggressive. The agent became more cautious near obstacles but began freezing in configurations with multiple obstacles, unable to commit to any path. Success rate dropped as timeout rate increased.

Increasing `W_FORMATION` from 0.05 to 0.1 was tested to improve formation recovery after obstacle navigation. No significant improvement in formation collapsing was observed.

`W_TIME` was increased from 0.001 to 0.005 to create stronger pressure against freezing behavior. This partially resolved the freeze-near-target issue in some configurations but agents still struggled to reach the target.

Reducing `W_GOAL` from 0.5 to 0.3 was tested to further reduce rushing behavior. The agent navigated more carefully but lost goal-seeking drive in open configurations, resulting in longer episodes and occasional timeouts even on baseline configs. Formation collapse was resolved in some cases, but freezing increased overall.

Increasing `R_COLLISION` from -15 to -30 was tested to make collision even more catastrophic. No meaningful change in behavior — episodes took longer but drones struggled to reach the target even in open configurations.

PPO hyperparameters were also adjusted — reducing `clip_range` from 0.2 to 0.1 and `learning_rate` from 3e-4 to 1e-4 to address the cliff pattern and training instability. This eliminated learning entirely: success rate dropped to 0%, collision rate reached 100%. The more conservative updates were unable to escape the flat reward landscape that persists in early training, confirming that the cliff pattern is caused by reward signal quality rather than update instability.

Several additional training runs were conducted with the same hyperparameters to assess training stability. In one run, the reported success rate dropped significantly compared to the best result. Investigation revealed this was not caused by training instability. The training curves showed the same delayed convergence pattern and the policy converged at a similar episode count. The drop was attributed to high variance in the success rate metric, which arises from the bimodal reward distribution: episodes with off-path obstacles consistently succeed while episodes with challenging random obstacle placements consistently fail, producing large swings in the rolling success rate regardless of the underlying policy quality.

To address the variance, the PPO entropy coefficient was reduced from 0.02 to 0.005 to reduce exploration and encourage the policy to exploit its learned behavior more consistently after convergence. This did not reduce the success rate variance meaningfully. However, an unexpected positive effect was observed: collision rate dropped to near 0%, suggesting the lower entropy made the policy more conservative and avoidance-oriented. The trade-off was that the more conservative policy also became more hesitant in open configurations.

Given these results, the decision was made to train longer with the previous best hyperparameters rather than continue tuning entropy. The longer run achieved 80% success rate and 20% collision rate, an improvement over the previous best of 72% success and 28% collision. While high variance in the success rate plot persisted, the curve was more saturated in the high-success region, indicating the policy had consolidated more firmly around a good basin. The practical improvement was most visible in test coverage: the previous model failed several wall sliding test configurations, while the longer-trained model passed almost all of them, demonstrating that the additional training time produced a more generalizable policy rather than just a marginally better metric.

Across all additional experiments, no configuration outperformed the version with `BASE_SAFETY_R=12.0`, `AGENT_SAFETY_R=4.0`, `ARRIVAL_THRESH=8.0`, and `W_GOAL=0.5`. That configuration is used as the final model.

**Wall Sliding Comparison**

A separate training run with wall sliding disabled showed no significant difference in test scores. Success rate dropped from 72% to 68%. This is expected: the standard test configurations place start at (15,15) and target at (85,85), routing the swarm through the grid center with minimal wall contact. To properly demonstrate wall sliding behavior, five additional test configurations were designed specifically to force the swarm near grid boundaries: placing targets in corners, creating obstacle channels near walls, and blocking the center to force wall-adjacent navigation. These are documented in TESTING.md and run via test_wall_sliding.py.
