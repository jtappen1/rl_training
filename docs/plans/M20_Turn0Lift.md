# M20 Turn0Lift

Task: `Rough-Deeprobotics-M20-Turn0Lift-v0`.
Experiment directory: `deeprobotics_m20_turn0lift`.

This extends Turn0 directly with the agreed turning changes. DR1, the all-leg
-2.5e-5 torque cost, global action-rate (-0.01) and global second-difference
(-0.025) costs remain unchanged. Hip-y/knee pure-turn exemptions remain unchanged.

| Term | Setting |
| --- | --- |
| PPO entropy coefficient | 0.006 (Turn0 baseline: 0.003); other PPO settings unchanged |
| Additional hipx torque | -2e-4, defined in Turn0Lift |
| Additional hipx second difference | -0.0125, raw actions, reset-safe per-environment history |
| Hipx posture | Effective -2 during pure turns; original -3 elsewhere and lateral exemption retained |
| Terrain-relative diagonal lift | +2, target clearance 0.025 m, no bonus after 0.3 s continuously airborne |

Pure turns use abs(yaw command) > 0.1 rad/s and planar command norm < 0.1 m/s.
The extra smoothness, torque and lift terms follow the existing gait-level curriculum.
The lift term requires one diagonal pair grounded and the other airborne. Its
score ramps to 2.5 cm and declines above the target; it does not impose a gait
phase or require alternation. This is a shaping incentive, not a guarantee of
lifting the loaded wheel, and repeated tapping must still be evaluated.

Four training-only ground rays sample terrain beneath wheel centers. Clearance
subtracts the vertical extent of the tilted M20 collision cylinder (radius 9 cm,
half width 2.7 cm). These sensors do not change actor or critic observations.
Invalid rays earn no lift reward. Single-ray local ground height is approximate
at edges and on slopes; out-of-contact gating prevents grounded bumps earning it.

Validation: run `scripts/tests/check_m20_turn0lift.py` with the Isaac Lab Python.
It checks registration, inherited settings, physics stepping, rays, partial
resets, second differences through zero, posture gates and terrain-relative lifts.

Training example (from repository root, Isaac Lab environment active):

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Rough-Deeprobotics-M20-Turn0Lift-v0 --num_envs 8192 --max_iterations 3000 --headless
```

No training is launched by the smoke check. Compare against Turn0
at matched achieved yaw rates: hipx RMS/p95 torque, effort in other joints,
yaw response, clearance, contact loads, action oscillation and touchdown loads.
Include both turn directions, driving arcs, flat and rough terrain. Validate
promising results across seeds before attributing gains to the combined change.
