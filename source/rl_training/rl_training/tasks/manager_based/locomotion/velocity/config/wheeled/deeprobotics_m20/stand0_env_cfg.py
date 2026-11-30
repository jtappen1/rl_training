# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Stand0: Turn0 (no history) with the standstill wheel-creep penalty moved onto the wheel target.

Every policy so far (vendor, Cmd1, Turn0, Turn1) fails the eval standstill gate: at zero command the wheel
velocity target reaches 4.7-7.5 rad/s (gate 0.5 rad/s). Cmd1's wheel_vel_penalty only sees the measured wheel
speed, which stays near zero in sim while a loaded wheel stalls against its target; on hardware that target
becomes creep. Stand0 penalizes the target directly:

| Change                          | Turn0                                  | Stand0                                       |
| ------------------------------- | -------------------------------------- | -------------------------------------------- |
| wheel_vel_penalty               | -0.05 x sum |wheel speed|, cmd ~0      | removed                                      |
| wheel_target_standstill (new)   | -                                      | -0.1 x sum |wheel target| (rad/s), cmd < 0.1 |

At 5 rad/s on each wheel this is about -2 per step; at the 0.5 rad/s gate about -0.2. Not scaled by gait_level.
The command norm includes the yaw rate, so turn-in-place is unaffected.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg

WHEEL_TARGET_STANDSTILL_WEIGHT = -0.1


@configclass
class DeeproboticsM20Stand0EnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # weight 0 (not None): disable_zero_weight_rewards() below removes it
        self.rewards.wheel_vel_penalty.weight = 0.0

        self.rewards.wheel_target_standstill = RewTerm(
            func=mdp.wheel_target_standstill,
            weight=WHEEL_TARGET_STANDSTILL_WEIGHT,
            params={"command_name": "base_velocity", "action_name": "joint_vel", "command_threshold": 0.1},
        )

        if self.__class__.__name__ == "DeeproboticsM20Stand0EnvCfg":
            self.disable_zero_weight_rewards()
