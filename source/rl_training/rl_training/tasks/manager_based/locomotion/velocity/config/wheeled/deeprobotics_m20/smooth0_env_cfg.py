"""Smooth0: Turn0Height (run 7 settings) retuned for skid-steer turning and smoother actions. Values are run 5's.

Only existing terms are retuned or turned off; no reward is added.

| Term                  | Turn0Height (run 7)              | Smooth0                                          |
| --------------------- | -------------------------------- | ------------------------------------------------ |
| turn_terrain_lift     | +5                               | off: the robot should find its own small lifts   |
| stand_still_outward   | -10                              | off: wheel_sideways' 2 cm outward limit covers it |
| wheel_sideways        | 4 cm in or out (+1 cm turning), -10 | 2 cm out; 2 cm in, 5 cm in when turning in place; -20 |
| wheel_footprint       | 8 cm forward/back                | unchanged (6 cm in run 1 broke 2 m/s driving)     |
| body_height           | free 0.54-0.63 m                 | free 0.56-0.63 m (0.58 in runs 1-2 broke 2 m/s)  |
| wheel_lateral_slip    | -0.5                             | -1.0: skidding costs more, so lifting a wheel pays |
| action_rate_l2        | -0.01                            | -0.02                                            |
| action_smooth_l2      | -0.025                           | -0.05                                            |
| action_smooth_l2_hipx | -0.0125                          | -0.025                                           |
| ang_vel_xy_l2         | -0.02                            | -0.06: abrupt command changes rocked the robot    |
| track_ang_vel_z_fine  | 1.0                              | 2.5: pulls on steady-state yaw error (run 4)      |
| joint_torques_l2      | -3.5e-5                          | -5e-5 (run 5)                                     |
| hipx_torques_l2       | -2e-4                            | -3e-4 (run 5)                                     |
"""
from isaaclab.utils import configclass

from .turn0height_env_cfg import DeeproboticsM20Turn0HeightEnvCfg

SIDEWAYS_OUTWARD_LIMIT = 0.02
SIDEWAYS_INWARD_LIMIT = 0.02
SIDEWAYS_TURN_EXTRA_INWARD = 0.03  # inward limit 5 cm when turning in place
SIDEWAYS_WEIGHT = -20.0  # 1 cm past a limit costs 0.2/s per wheel
FOOTPRINT_FORWARD = 0.08
BODY_HEIGHT_MIN, BODY_HEIGHT_MAX = 0.56, 0.63
WHEEL_SLIP_WEIGHT = -1.0
ACTION_RATE_WEIGHT = -0.02
ACTION_SMOOTH_WEIGHT = -0.05
ACTION_SMOOTH_HIPX_WEIGHT = -0.025
YAW_FINE_WEIGHT = 2.5  # was 1.0; std 0.35 term, pulls on steady-state yaw error
JOINT_TORQUE_WEIGHT = -5e-5  # was -3.5e-5
HIPX_TORQUE_WEIGHT = -3e-4  # was -2e-4
ANG_VEL_XY_WEIGHT = -0.06  # vendor -0.02


@configclass
class DeeproboticsM20Smooth0EnvCfg(DeeproboticsM20Turn0HeightEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.turn_terrain_lift.weight = 0.0
        r.stand_still_outward.weight = 0.0

        r.wheel_sideways.weight = SIDEWAYS_WEIGHT
        r.wheel_sideways.params["limit"] = SIDEWAYS_INWARD_LIMIT
        r.wheel_sideways.params["outward_limit"] = SIDEWAYS_OUTWARD_LIMIT
        r.wheel_sideways.params["turn_extra"] = SIDEWAYS_TURN_EXTRA_INWARD

        r.wheel_footprint.params["deadband"] = (FOOTPRINT_FORWARD, r.wheel_footprint.params["deadband"][1])

        r.body_height.params["target_height"] = (BODY_HEIGHT_MIN + BODY_HEIGHT_MAX) / 2
        r.body_height.params["deadband"] = (BODY_HEIGHT_MAX - BODY_HEIGHT_MIN) / 2

        r.wheel_lateral_slip.weight = WHEEL_SLIP_WEIGHT
        r.action_rate_l2.weight = ACTION_RATE_WEIGHT
        r.action_smooth_l2.weight = ACTION_SMOOTH_WEIGHT
        r.action_smooth_l2_hipx.weight = ACTION_SMOOTH_HIPX_WEIGHT
        r.track_ang_vel_z_fine.weight = YAW_FINE_WEIGHT
        r.joint_torques_l2.weight = JOINT_TORQUE_WEIGHT
        r.hipx_torques_l2.weight = HIPX_TORQUE_WEIGHT
        r.ang_vel_xy_l2.weight = ANG_VEL_XY_WEIGHT

        if self.__class__.__name__ == "DeeproboticsM20Smooth0EnvCfg":
            self.disable_zero_weight_rewards()
