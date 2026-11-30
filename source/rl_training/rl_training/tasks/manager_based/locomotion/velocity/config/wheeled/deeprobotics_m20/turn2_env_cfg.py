# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2: Turn1 with the Turn0 yaw kernel back, plus a small stepping reward on rough ground only.

Turn1 (tighter yaw kernel, 16k envs x 2500 it) got stuck more than Turn0 when turning on hard rough ground and
lifted its wheels less. Turn2 keeps Turn1's history and command mix, restores the Turn0 yaw weights, and pays a
modest turn-in-place stepping reward only where the height scan shows bumps, boxes or steps.

| Change                         | Turn0              | Turn1               | Turn2                                    |
| ------------------------------ | ------------------ | ------------------- | ---------------------------------------- |
| Yaw tracking weights (wide/fine)| 3.0 / 1.0         | 1.5 / 3.0           | 3.0 / 1.0 (Turn0)                        |
| Turn-in-place samples          | 10 %               | 20 %                | 20 %                                     |
| Policy observation history     | none               | 5 steps             | 5 steps                                  |
| feet_air_time_turn_rough (new) | -                  | -                   | +10, turn in place, rough ground only    |

feet_air_time_turn_rough is the vendor turn-in-place air-time term (sum over wheels of air_time - 0.2 s at
touchdown, wheel must have lifted >= 3 cm) at 1/5 of the vendor weight (50), multiplied by a roughness ramp:
0 when the mean |second difference| of the 1.6 x 1.0 m height scan is below 0.5 cm, 1 above 2 cm. Planes and
slopes read as 0, so skid-steer on smooth ground is still free. Offline check on synthetic 0.1 m grids:

| surface                       | roughness (m) | reward scale |
| ----------------------------- | ------------- | ------------ |
| flat, 15 deg slope            | 0.000         | 0            |
| random noise up to 2 / 5 cm   | 0.013 / 0.030 | 0.5 / 1      |
| random noise up to 8 / 16 cm  | 0.046 / 0.095 | 1 / 1        |
| boxes 5 / 10 cm               | 0.007 / 0.020 | 0.1 / 1      |
| stairs 10 cm                  | 0.035         | 1            |

Like the vendor gait terms it is also scaled by gait_level (0 -> 1 as the mean terrain level goes 0 -> 3).
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .turn1_env_cfg import DeeproboticsM20Turn1EnvCfg

YAW_VENDOR_WEIGHT = 3.0  # Turn0 values
YAW_FINE_WEIGHT = 1.0
ROUGH_STEP_WEIGHT = 10.0  # vendor turn-in-place air-time weight is 50
ROUGH_LO_M, ROUGH_HI_M = 0.005, 0.02  # m of mean |2nd difference|; see table in the docstring


@configclass
class DeeproboticsM20Turn2EnvCfg(DeeproboticsM20Turn1EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ------------------------------1. Turn0 yaw kernel------------------------------
        self.rewards.track_ang_vel_z_exp.weight = YAW_VENDOR_WEIGHT
        self.rewards.track_ang_vel_z_fine.weight = YAW_FINE_WEIGHT

        # ------------------------------2. stepping reward on rough ground, turning in place------------------------------
        self.rewards.feet_air_time_turn_rough = RewTerm(
            func=mdp.feet_air_time_turn_rough,
            weight=ROUGH_STEP_WEIGHT,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "asset_cfg": SceneEntityCfg("robot", body_names=self.foot_link_name),
                "height_sensor_cfg": SceneEntityCfg("height_scanner"),
                "threshold": 0.2,
                "cmd_threshold": 0.1,
                "lin_cmd_max": 0.5,
                "foot_height_threshold": 0.03,
                "rough_lo": ROUGH_LO_M,
                "rough_hi": ROUGH_HI_M,
            },
        )

        if self.__class__.__name__ == "DeeproboticsM20Turn2EnvCfg":
            self.disable_zero_weight_rewards()
