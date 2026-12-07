# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2TS: Turn2T with a 1.5x stronger action-smoothness penalty. The only change from Turn2T.

Turn2TN (Turn2T minus the lift hint, plus this smoothness change) at 3k vs Turn2T 3k: high-frequency action power
21.3 -> 18.8 %, no large pre-clip torque spikes (knee peak 242 -> 79 N*m), stopping distance 0.20 -> 0.09 m,
1.5 m/s vx error 0.101 -> 0.054; but terrain_turn success at 0.5 rad/s fell 68 -> 50 %, which points at removing the
lift hint. So this keeps the lift hint and takes only the smoothness change.

| Term             | Turn2T          | Turn2TS |
| ---------------- | --------------- | ------- |
| action_smooth_l2 | -0.025 (vendor) | -0.0375 |

action_smooth_l2 = sum over all 16 actions of (a_t - 2 a_t-1 + a_t-2)^2, x gait_level; ~-0.54 per episode in
Turn2T 8k, ~-0.8 at 1.5x. Everything else is Turn2T (scrub power -0.03, lift hint +2.0, leg torque -1e-4).
"""

from isaaclab.utils import configclass

from .turn2t_env_cfg import DeeproboticsM20Turn2TEnvCfg

ACTION_SMOOTH_WEIGHT = -0.0375  # Turn2T / vendor: -0.025


@configclass
class DeeproboticsM20Turn2TSEnvCfg(DeeproboticsM20Turn2TEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.action_smooth_l2.weight = ACTION_SMOOTH_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Turn2TSEnvCfg":
            self.disable_zero_weight_rewards()
