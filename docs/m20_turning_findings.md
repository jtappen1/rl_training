# M20 turning: findings guiding Turn0Lift

Current comparison: **Turn0 → Turn0Lift**. Turn0Lift is implemented
and smoke-tested; its policy performance has not been measured.

| Finding | Consequence for the current experiment | Evidence |
| --- | --- | --- |
| Hipx can remain near its default angle while pushing hard against the ground. Position deviation and mechanical power do not adequately charge stationary bracing. | Penalize hipx torque directly. | [Turn0Tq evaluation](../logs/eval_turn0tq.log): nominal hipx RMS 11.62 → 9.93 Nm, with increased hip-y/knee effort. |
| Stronger penalties on all leg torques can reduce forward-speed tracking and responsiveness. | Keep extra effort cost specific to hipx; monitor load transferred to other joints. | [Turn2T evaluation](../logs/eval_turn2t.log). |
| Extra hipx action-rate cost had tracking and rough-turn regressions. | Test modest second-difference smoothing and measure yaw response as well as jitter. | [Turn0Rate evaluation](../logs/eval_turn0rate.log). |
| Strong scrub-power cost can make turning less attractive. | Retain Turn0's slip cost for this experiment. | [Turn0Scrub evaluation](../logs/eval_turn0scrub.log): randomized slow rough-turn success 19.73% → 1.953%; arc yaw error 0.128 → 0.234 rad/s, comparing baseline model_4999 with model_4000. |
| Lift shaping showed useful rough-turn behavior, but comparing diagonal wheel heights does not establish terrain clearance. | Use local ground rays, wheel geometry and contact state for the 2.5 cm target. | [Turn2 evaluation](../logs/eval_turn2.log), [lift ablation](../logs/eval_tn_t12.log). |
| Hip-y/knee posture is already exempt during pure turns; hipx posture is not. | Relax only hipx turning posture from -3 to -2 initially. | Active `rough_env_cfg.py` and `cmd1_env_cfg.py`. |

These observations come from individual saved comparisons, with different
checkpoints and evaluation passes. Confirm improvements at matched achieved yaw
rates and across seeds. Lower hipx effort alone is insufficient if the robot
turns less, chatters, or transfers excessive load to other joints.

See [the current experiment settings](plans/M20_Turn0Lift.md) and
[domain-randomization observations](domain_randomization.md).
