# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn1bC: Turn1b with a re-balanced command mix. Rewards are identical to Turn1b.

Compare against Turn1b: the command mix is the only difference.

The real robot (sdk_deploy) feeds raw (vx, vy, wz) from keyboard / gamepad / ROS 2 straight into the policy;
there is no heading controller at deployment. Raw wz therefore stays dominant. Heading envs are brought back
in the general pool only as a source of smoothly varying wz while driving.

| Slot (fraction of envs)   | Cmd1 / Turn0 / Turn1b   | Turn1bC                 |
| ------------------------- | ----------------------- | ----------------------- |
| Zero command              | 20 %                    | 20 % (unchanged)        |
| vy only (wz = 0)          | 10 %                    | 5 %                     |
| vx only (wz = 0)          | 15 %                    | 8 %                     |
| Turn in place (raw wz)    | 10 %                    | 15 %                    |
| General pool              | 45 %                    | 52 %                    |
|   of which heading        | 20 % -> 9 % of envs     | 40 % -> 20.8 % of envs  |
|   of which raw wz U(+-2)  | 80 % -> 36 % of envs    | 60 % -> 31.2 % of envs  |
| Total raw wz              | 46 %                    | 46.2 %                  |
| Total heading             | 9 %                     | 20.8 %                  |

Turn in place stays raw (constant wz from +-2): it matches what the robot receives and trains sustained turn
rates; heading turn-in-place decays to ~0 within ~6 s and mostly duplicates the zero-command slot.
"""

from isaaclab.utils import configclass

from .turn1b_env_cfg import DeeproboticsM20Turn1bEnvCfg

REL_ONLY_LIN_Y_ENVS = 0.05
REL_ONLY_LIN_X_ENVS = 0.08
REL_ONLY_ANG_Z_ENVS = 0.15
REL_HEADING_ENVS = 0.4  # of the general pool


@configclass
class DeeproboticsM20Turn1bCEnvCfg(DeeproboticsM20Turn1bEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        cmd = self.commands.base_velocity
        cmd.rel_only_lin_y_envs = REL_ONLY_LIN_Y_ENVS
        cmd.rel_only_lin_x_envs = REL_ONLY_LIN_X_ENVS
        cmd.rel_only_ang_z_envs = REL_ONLY_ANG_Z_ENVS
        cmd.rel_heading_envs = REL_HEADING_ENVS
        # only_ang_z_heading stays False (set in Cmd1): turn-in-place samples use raw wz

        if self.__class__.__name__ == "DeeproboticsM20Turn1bCEnvCfg":
            self.disable_zero_weight_rewards()
