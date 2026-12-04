# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2T: Turn2 with a 4x stronger leg torque penalty. The only change from Turn2.

Turn2 (scrub power + light lift hint) fixed turning in place on rough ground (terrain_turn mean success 61 -> 84 %,
yaw error 0.46 -> 0.28 rad/s vs Turn0) but raised sustained leg load: knee RMS torque in plain driving
(linear_tracking) 7.3 -> 10.6 N*m (+45 %), and pre-clip peaks (hipx 73 -> 119, wheel 57 -> 92 N*m, mostly in pushes
and stair impacts). Time at the torque limit stays ~0.005 %, so the target is the sustained (RMS) load, which a
torque^2 penalty addresses directly; action-rate penalties would mostly slow the policy down.

| Term              | Turn2                                         | Turn2T      |
| ----------------- | --------------------------------------------- | ----------- |
| joint_torques_l2  | -2.5e-5 x sum tau^2, 12 leg joints, gait_level | -1.0e-4     |

In Turn2 the term cost -0.081 per episode (iteration 2999); 4x puts it at ~-0.3, the size of each posture penalty
and ~4 % of the tracking reward (~7.6). Watch terrain_turn: turning on rough ground costs torque, so too strong a
penalty would bring back "don't turn".
"""

from isaaclab.utils import configclass

from .turn2_env_cfg import DeeproboticsM20Turn2EnvCfg

LEG_TORQUE_WEIGHT = -1.0e-4  # Turn2 / vendor: -2.5e-5


@configclass
class DeeproboticsM20Turn2TEnvCfg(DeeproboticsM20Turn2EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # already restricted to leg_joint_names in rough_env_cfg
        self.rewards.joint_torques_l2.weight = LEG_TORQUE_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Turn2TEnvCfg":
            self.disable_zero_weight_rewards()
