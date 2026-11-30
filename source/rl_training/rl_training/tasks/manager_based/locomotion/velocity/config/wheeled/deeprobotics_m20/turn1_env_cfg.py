# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn1: Turn0 + task pressure to turn properly on rough ground, and proprioceptive history.

The rough_turning eval showed Turn0 skid-steers everywhere and gets stuck on hard rough ground and 10 cm
boxes (yaw error 2-3x the vendor's, wheels lifted less than on flat ground). Turn1 does not reward a gait;
it makes a stalled turn cost more and lets the policy notice it is caught:

| Change                       | Turn0                               | Turn1                                       |
| ---------------------------- | ----------------------------------- | ------------------------------------------- |
| Yaw tracking, vendor term    | std 0.707, weight 3.0               | std 0.707, weight 1.5 (kept for gradient)   |
| Yaw tracking, fine term      | std 0.35, weight 1.0                | std 0.35, weight 3.0                        |
| Turn-in-place samples        | 10 %                                | 20 %                                        |
| Policy observation history   | none (current step only)            | last 5 policy steps (0.1 s), every term     |

Share of the yaw reward kept (sum of both terms / maximum):

| yaw error (rad/s)              | Turn0 | Turn1 |
| ------------------------------ | ----- | ----- |
| 0.15 (good tracking on flat)   | 92 %  | 87 %  |
| 0.35                           | 68 %  | 51 %  |
| 0.70 (stuck at half of 1.5)    | 29 %  | 14 %  |

History: Isaac Lab stacks history per term, so the policy input is
[ang_vel(t-4..t), gravity(t-4..t), command(t-4..t), joint_pos(t-4..t), joint_vel(t-4..t), last_action(t-4..t)],
oldest first inside each term. Deployment code must build the observation in that order. The critic is unchanged.
"""

from isaaclab.utils import configclass

from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg

YAW_VENDOR_WEIGHT = 1.5
YAW_FINE_WEIGHT = 3.0
REL_ONLY_ANG_Z_ENVS = 0.20
POLICY_HISTORY_LENGTH = 5


@configclass
class DeeproboticsM20Turn1EnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ------------------------------1. stalled turns cost more------------------------------
        self.rewards.track_ang_vel_z_exp.weight = YAW_VENDOR_WEIGHT
        self.rewards.track_ang_vel_z_fine.weight = YAW_FINE_WEIGHT

        # ------------------------------2. more turn-in-place practice------------------------------
        self.commands.base_velocity.rel_only_ang_z_envs = REL_ONLY_ANG_Z_ENVS

        # ------------------------------3. proprioceptive history for the policy------------------------------
        self.observations.policy.history_length = POLICY_HISTORY_LENGTH
        self.observations.policy.flatten_history_dim = True

        if self.__class__.__name__ == "DeeproboticsM20Turn1EnvCfg":
            self.disable_zero_weight_rewards()
