# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn1b: Turn1 with the L1 base roll/pitch-rate penalty at the paper's weight (-0.4 instead of -1.2).

Still a single change against Turn0 (L2 -> L1 angular-rate penalty); only the weight differs from Turn1.

| Term           | Turn0                 | Turn1                 | Turn1b                |
| -------------- | --------------------- | --------------------- | --------------------- |
| ang_vel_xy_l2  | -0.02 x (wx^2 + wy^2) | 0 (removed)           | 0 (removed)           |
| ang_vel_xy_l1  | -                     | -1.2 x (|wx| + |wy|)  | -0.4 x (|wx| + |wy|)  |

Why: Turn1's -1.2 (paper value scaled ~3x for our larger tracking budget) settled at ~-0.95 per episode, ~15 % of
the tracking reward and ~40x Turn0's L2 term. It slowed the terrain curriculum (mean level 3.76 vs 5.01 at 3k),
dropped 1.5 m/s push survival from 99.8 % to 90.4 %, and did not improve yaw tracking, while reducing lateral
drift (vy error -12 to -43 %) and standstill drift. Turn1b checks whether those gains survive at a third of the
weight. gait_level scaling is kept, as in Turn1, so the only difference from Turn1 is the weight.
"""

from isaaclab.utils import configclass

from .turn1_env_cfg import DeeproboticsM20Turn1EnvCfg

ANG_VEL_XY_L1_WEIGHT = -0.4


@configclass
class DeeproboticsM20Turn1bEnvCfg(DeeproboticsM20Turn1EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.ang_vel_xy_l1.weight = ANG_VEL_XY_L1_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Turn1bEnvCfg":
            self.disable_zero_weight_rewards()
