"""Turn0Height: replace the posture penalties with a strong body-height penalty.

Base: Turn0Lift. hipx/hipy/knee posture and joint_mirror are off. Body height and wheel footprint are on, both with
a deadband and both relaxed on uneven ground. stand_still ignores in-place turns and is stronger, since the posture
terms no longer hold the standing pose. Stronger lift. Run 6 added the sideways, standstill-outward and
landing-speed penalties. Run 7: 1 cm more sideways room when turning in place, sideways cost at full strength on
uneven ground, half the landing-speed cost, and left/right mirrored training data (see the runner cfg). These are
run 7's settings, the best policy on the robot.
"""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.mdp.turn_lift import (
    WheelLandingSpeed, base_height_above_wheels_l2, stand_still_all_commands_l1, stand_still_wheels_outward_l1,
    wheel_footprint_l2, wheel_sideways_l1,
)
from .turn0lift_env_cfg import WHEELS, DeeproboticsM20Turn0LiftEnvCfg

# Default standing height is 0.57 m. Free from 0.54 to 0.63 m. Cost per second past that: 2 cm 0.4, 5 cm 2.5.
# Run 1 used 0.51-0.63 m at -500 and drove at or below the bottom of the range (0.48-0.51 m).
BODY_HEIGHT_TARGET = 0.585
BODY_HEIGHT_DEADBAND = 0.045
BODY_HEIGHT_WEIGHT = -1000.0
# Wheel centers in the base frame at the default joint angles, in WHEELS order (fl, hr, fr, hl).
WHEEL_NOMINAL_XY = [[0.314, 0.227], [-0.314, -0.227], [0.314, -0.227], [-0.314, 0.227]]
# Free movement of each wheel (forward, sideways). Sideways was 8 cm in runs 2 and 3, which left the stance skewed:
# run 3's wheels were over 5 cm out or in 22 % of the time at 2 m/s (Turn0Lift 3 %).
FOOTPRINT_DEADBAND = (0.08, 0.05)
# One wheel 5 cm past the deadband costs 0.5/s. Off in run 1 (wheels past 8 cm 86 % of the time at 2 m/s);
# -100 in runs 2 and 3 (91 % and 49 %).
FOOTPRINT_WEIGHT = -200.0
# Keeps wheels within about 5 cm sideways, in or out. The squared cost above is nearly zero just past its limit, so this
# one is linear and starts at 4 cm: 1 cm past costs 0.1/s per wheel.
SIDEWAYS_LIMIT = 0.04
SIDEWAYS_WEIGHT = -10.0
# Turning in place gets 1 cm more sideways room (about 6 cm), here and in the footprint deadband, so planted wheels
# can follow the turn longer before they must lift or scrape. Run 6 scraped more than run 5 (0.20-0.28 m/s at 2 rad/s).
TURN_EXTRA_SIDEWAYS = 0.01
# Sideways cost on uneven ground. Run 6 (scale 0.1) pulled its front wheels 7 cm (15 deg ramp) and 11 cm (10 cm
# stairs) closer together going down. Run 7 (1.0) cut that to 4 and 6 cm; the stairs-descent test fell from 91 % to
# 21 %, but on the robot run 7 was the best policy. Forward/back reach and body height keep their relief.
SIDEWAYS_UNEVEN_SCALE = 1.0
STAND_STILL_WEIGHT = -3.0  # was -1
# Extra cost at standstill for wheels more than 1 cm outward, so the legs step back in after a turn. Inward is free.
STAND_OUTWARD_WEIGHT = -10.0
LANDING_SPEED_WEIGHT = -2.5  # -5 in run 6: typical lift at 1 rad/s fell from 1.6 cm (run 5) to 1.25 cm
# Height costs 5x less and footprint 10x less where the ground under the wheels differs by more than 8 cm, so the legs can
# reach on stairs. Run 2 without this fell from 91 % to 43 % on 10 cm stairs. The medium rough terrain (noise
# 1-8 cm) keeps the full cost.
UNEVEN_THRESHOLD = 0.08
UNEVEN_SCALE = 0.2
FOOTPRINT_UNEVEN_SCALE = 0.1  # keeps the stairs cost at run 3's -20 (run 3: 86 % on 10 cm stairs)
LEG_TORQUE_WEIGHT = -3.5e-5  # -2.5e-5 in run 3: knee p99 87 Nm on terrain; -5e-5 in run 2: speed error 0.21 at 2 m/s
HEIGHT_LIFT_WEIGHT = 5.0  # was 2 (run 1)


@configclass
class DeeproboticsM20Turn0HeightEnvCfg(DeeproboticsM20Turn0LiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.hipx_joint_pos_penalty.weight = 0.0
        self.rewards.hipy_joint_pos_penalty.weight = 0.0
        self.rewards.knee_joint_pos_penalty.weight = 0.0
        self.rewards.joint_mirror.weight = 0.0
        self.rewards.stand_still.func = stand_still_all_commands_l1
        self.rewards.stand_still.weight = STAND_STILL_WEIGHT
        self.rewards.joint_torques_l2.weight = LEG_TORQUE_WEIGHT
        self.rewards.turn_terrain_lift.weight = HEIGHT_LIFT_WEIGHT
        self.rewards.body_height = RewTerm(
            func=base_height_above_wheels_l2, weight=BODY_HEIGHT_WEIGHT,
            params={
                "target_height": BODY_HEIGHT_TARGET,
                "deadband": BODY_HEIGHT_DEADBAND,
                "height_sensor_names": [f"turn_ground_{wheel}" for wheel in WHEELS],
                "asset_cfg": SceneEntityCfg("robot"),
                "uneven_threshold": UNEVEN_THRESHOLD,
                "uneven_scale": UNEVEN_SCALE,
            },
        )
        self.rewards.wheel_footprint = RewTerm(
            func=wheel_footprint_l2, weight=FOOTPRINT_WEIGHT,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=WHEELS, preserve_order=True),
                "nominal_xy": WHEEL_NOMINAL_XY,
                "deadband": FOOTPRINT_DEADBAND,
                "height_sensor_names": [f"turn_ground_{wheel}" for wheel in WHEELS],
                "uneven_threshold": UNEVEN_THRESHOLD,
                "uneven_scale": FOOTPRINT_UNEVEN_SCALE,
                "command_name": "base_velocity",
                "turn_extra_sideways": TURN_EXTRA_SIDEWAYS,
            },
        )
        wheels = SceneEntityCfg("robot", body_names=WHEELS, preserve_order=True)
        self.rewards.wheel_sideways = RewTerm(
            func=wheel_sideways_l1, weight=SIDEWAYS_WEIGHT,
            params={
                "asset_cfg": wheels,
                "nominal_xy": WHEEL_NOMINAL_XY,
                "limit": SIDEWAYS_LIMIT,
                "height_sensor_names": [f"turn_ground_{wheel}" for wheel in WHEELS],
                "uneven_threshold": UNEVEN_THRESHOLD,
                "uneven_scale": SIDEWAYS_UNEVEN_SCALE,
                "command_name": "base_velocity",
                "turn_extra": TURN_EXTRA_SIDEWAYS,
            },
        )
        self.rewards.stand_still_outward = RewTerm(
            func=stand_still_wheels_outward_l1, weight=STAND_OUTWARD_WEIGHT,
            params={"command_name": "base_velocity", "asset_cfg": wheels, "nominal_xy": WHEEL_NOMINAL_XY},
        )
        self.rewards.wheel_landing_speed = RewTerm(
            func=WheelLandingSpeed, weight=LANDING_SPEED_WEIGHT,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEELS, preserve_order=True),
                "asset_cfg": wheels,
            },
        )
        if self.__class__.__name__ == "DeeproboticsM20Turn0HeightEnvCfg":
            self.disable_zero_weight_rewards()
