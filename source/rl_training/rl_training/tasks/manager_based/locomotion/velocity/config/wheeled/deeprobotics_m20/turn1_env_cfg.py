"""M20 Turn1: Turn0 with the base roll/pitch-rate penalty switched from L2 to L1.

| Term           | Turn0                     | Turn1                           |
| -------------- | ------------------------- | ------------------------------- |
| ang_vel_xy_l2  | -0.02 x (wx^2 + wy^2)     | 0 (removed)                     |
| ang_vel_xy_l1  | -                         | -1.2 x (|wx| + |wy|)            |

At 0.2 rad/s on one axis: L2 costs 0.0008 per step, L1 costs 0.24. Paper weight is -0.4; scaled ~3x for our
larger tracking budget (~11 per step). Scaled by gait_level (0 -> 1 as mean terrain level goes 0 -> 3, exp
ramp: ~0.14 at level 1, ~0.37 at level 2), like Turn0's slip and power terms, so it does not hold back early
learning. The full -1.2 only applies once mean terrain level reaches 3.
Targets body wobble and jerky turning.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg

ANG_VEL_XY_L1_WEIGHT = -1.2


@configclass
class DeeproboticsM20Turn1EnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.rewards.ang_vel_xy_l2.weight = 0.0
        self.rewards.ang_vel_xy_l1 = RewTerm(
            func=mdp.ang_vel_xy_l1,
            weight=ANG_VEL_XY_L1_WEIGHT,
            params={"scale_by_gait_level": True},
        )

        if self.__class__.__name__ == "DeeproboticsM20Turn1EnvCfg":
            self.disable_zero_weight_rewards()