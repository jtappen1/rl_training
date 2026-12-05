# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2T2: Turn2 with a 2x stronger leg torque penalty, halfway between Turn2 and Turn2T. The only change.

Turn2T (4x, -1e-4) cut knee RMS torque 9.8 -> 6.2 N*m and raised terrain_turn success 84 -> 89 %, but lost
forward-speed tracking: vx error at 2 m/s 0.086 -> 0.221, rise time 0.18 -> 0.28 s, push survival (1.5 m/s)
99.0 -> 97.7 %. 2x aims to keep most of the torque reduction while recovering top speed.

| Term              | Turn2                                          | Turn2T  | Turn2T2 |
| ----------------- | ---------------------------------------------- | ------- | ------- |
| joint_torques_l2  | -2.5e-5 x sum tau^2, 12 leg joints, gait_level | -1.0e-4 | -5.0e-5 |
"""

from isaaclab.utils import configclass

from .turn2_env_cfg import DeeproboticsM20Turn2EnvCfg

LEG_TORQUE_WEIGHT = -5.0e-5  # Turn2 / vendor: -2.5e-5, Turn2T: -1.0e-4


@configclass
class DeeproboticsM20Turn2T2EnvCfg(DeeproboticsM20Turn2EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # already restricted to leg_joint_names in rough_env_cfg
        self.rewards.joint_torques_l2.weight = LEG_TORQUE_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Turn2T2EnvCfg":
            self.disable_zero_weight_rewards()
