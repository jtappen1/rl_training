# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2TN: Turn2T without the diagonal-lift hint and with a 1.5x stronger action-smoothness penalty.

Turn2T's lift hint (rotation_gait_status, +2.0, one diagonal pair >= 2.5 cm and out of contact, turn in place only)
logged only +0.008 per episode at 3k and +0.02 at 8k (roughly 10 % of its maximum), but in play Turn2T 8k lifts its
legs a lot when turning. This run tests whether the lifting, and the rough-ground turning gains, come from the hint
or from the scrub-power penalty alone.

Smoothness: Turn2T 8k puts ~19 % of action power at high frequency (vendor 16 %), i.e. jitter that becomes vibration
and gearbox wear on hardware. action_smooth_l2 (sum over all 16 actions of (a_t - 2 a_t-1 + a_t-2)^2, x gait_level)
already cost ~-0.54 per episode in Turn2T 8k, the largest single penalty (~7 % of tracking reward), so the step is
modest: 1.5x puts it at ~-0.8. (4x on leg torque cost top speed in Turn2T.)

| Term                 | Turn2T                                       | Turn2TN |
| -------------------- | -------------------------------------------- | ------- |
| rotation_gait_status | +2.0, 2.5 cm, require_air, turn in place     | removed |
| action_smooth_l2     | -0.025 (vendor)                              | -0.0375 |

Everything else is Turn2T (scrub power -0.03, leg joint_torques_l2 -1e-4, Turn0 command mix and weights).
"""

from isaaclab.utils import configclass

from .turn2t_env_cfg import DeeproboticsM20Turn2TEnvCfg

ACTION_SMOOTH_WEIGHT = -0.0375  # Turn2T / vendor: -0.025


@configclass
class DeeproboticsM20Turn2TNEnvCfg(DeeproboticsM20Turn2TEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.rotation_gait_status.weight = 0.0
        self.rewards.action_smooth_l2.weight = ACTION_SMOOTH_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Turn2TNEnvCfg":
            self.disable_zero_weight_rewards()
