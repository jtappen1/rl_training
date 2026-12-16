# M20 policy: domain randomization

Based on one real run of our policy (`20240722_074737`). It has not been compared against sim, and existing training randomization was not checked.

## First: run the current policy in sim

- **Hipx moves freely in sim:** the ground contact is probably wrong. Fix nominal friction, then randomize around it.
- **Hipx is stuck in sim too:** the policy learned to push with its hips. Fix rewards and default pose instead.
- **Wheels reach full commanded speed in sim:** add the missing drag to the base model, then randomize.

## What to randomize

| Priority | Parameter | Starting range | Seen on the robot |
|---|---|---|---|
| 1 | Wheel-ground friction (sideways and forward separately if possible) | 0.4–1.2 * | Hipx covers only 20–30% of commanded motion |
| 1 | Wheel drag | 0–1.5 Nm per wheel | Wheels reach 60–68% of commanded speed, 0.8–1.0 Nm short |
| 2 | Observation delay and action delay | 0–20 ms each | Joint data usually under 1 ms old, 16 ms at p99 |
| 2 | Skipped policy steps | Hold last action 1–3 steps, ~1% of the time | 0.8% skipped, worst gap 77 ms |
| 3 | Base mass, centre of mass | ±10%, ±2 cm * | No specific problem seen |
| 3 | Pushes, uneven ground | Set in sim | No specific problem seen |

\* Typical starting value, not measured.

## Keep small

- **Motor gains and strength:** ±5–10%. Measured torque matches the PD formula (R² 0.95–0.98).
- **Joint sensor noise:** readings are very steady at standstill.

## Unknown

- **IMU noise and delay:** the IMU was not recorded. Keep modest randomization and record `/IMU_DATA` next run.
