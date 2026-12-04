# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn2: Turn0 with a load-aware scrub penalty and a light diagonal-lift hint when turning in place.

Base is Turn0 (not Turn1bC): on the terrain_turn eval (turn in place on rough_medium) Turn0 is the best of our
policies at 1-2 rad/s (randomized success at 2 rad/s: Turn0 96 %, Turn1b 70 %, Turn1bC 52 %), and it has lower
leg torques. Everything except the two terms below is exactly Turn0 (command mix, ang_vel_xy_l2, all weights).

Turning in place on the M20 means skid-steer, and Turn0's slip penalty charges the side-slip *speed*, which is
fixed by the turn geometry: unloading a wheel does not lower it, so the only way to pay less is not to turn
(Turn0 turns 16 % of the commanded angle at 0.5 rad/s on rough ground). Goal: skid-steer, but lightly unload /
lift the scrubbing wheels.

| Term                   | Turn0                                 | Turn2                                                 |
| ---------------------- | ------------------------------------- | ----------------------------------------------------- |
| wheel_lateral_slip     | -0.5 x sum |v_axle| (m/s), always on  | removed                                               |
| wheel_scrub_power      | -                                     | -0.03 x sum |F_axle| x |v_axle| (W), always on         |
| rotation_gait_status   | removed                               | +2.0, one diagonal pair in the air >= 2.5 cm, turn in place |

Scrub weight: first sized from statics (34.5 kg, ~85 N per wheel, side friction ~0.8 x 85 = 68 N at full load, so
-0.5 / 68 = -0.0075 per W). In the first run (2026-12-03_01-11-02, stopped at iteration 719) that was ~4x weaker
than Turn0's slip term at the same point (per unit gait_level: -0.034 vs -0.13 per episode): real side forces are
well below full-load friction most of the time. -0.03 matches Turn0's slip term as actually experienced, so the
only intended difference is that unloading a scrubbing wheel lowers the cost. Rolling is still free. The side
force is clipped at 300 N per wheel against impact spikes.

Lift hint: the vendor weight (+2) at half the vendor height (2.5 cm), gated to turn in place (|v_cmd| < 0.5,
|wz_cmd| > 0.05), requiring the lifted pair to be out of contact (on rough ground a grounded pair on a bump would
otherwise count). At +0.5 the first run logged +0.0006 per episode (~2 % of its maximum), too small to steer
exploration. Even always lifting, +2 is worth ~0.15-0.3 per episode against ~7 for tracking. The vendor's +50
air-time and +15 gait-symmetry terms stay off: no scripted gait.

Both terms are scaled by gait_level (as the slip term was). Everything else is Turn0.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg

SCRUB_POWER_WEIGHT = -0.03
SCRUB_MAX_FORCE = 300.0  # N per wheel
LIFT_WEIGHT = 2.0
LIFT_HEIGHT = 0.025  # m


@configclass
class DeeproboticsM20Turn2EnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ------------------------------1. slip speed -> scrub power------------------------------
        self.rewards.wheel_lateral_slip.weight = 0.0
        self.rewards.wheel_scrub_power = RewTerm(
            func=mdp.wheel_scrub_power,
            weight=SCRUB_POWER_WEIGHT,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name),
                "asset_cfg": SceneEntityCfg("robot", body_names=self.foot_link_name),
                "axle_axis": (0.0, 1.0, 0.0),
                "max_force": SCRUB_MAX_FORCE,
            },
        )

        # ------------------------------2. light diagonal lift when turning in place------------------------------
        # params (diagonal groups, wheel bodies) are still set from rough_env_cfg; Turn0 only zeroed the weight,
        # and disable_zero_weight_rewards() only runs in the leaf class, so the term still exists here
        lift = self.rewards.rotation_gait_status
        lift.weight = LIFT_WEIGHT
        lift.params["target_height"] = LIFT_HEIGHT
        lift.params["require_air"] = True

        if self.__class__.__name__ == "DeeproboticsM20Turn2EnvCfg":
            self.disable_zero_weight_rewards()
