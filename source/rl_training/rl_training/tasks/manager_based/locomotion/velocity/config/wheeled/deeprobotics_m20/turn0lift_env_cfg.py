"""Turn0Lift: targeted hipx smoothing/effort, relaxed turn posture, and 2.5 cm lifts.

Pure-turn gate: |wz command| > 0.1 rad/s and ||vxy command|| < 0.1 m/s.
Inherited Turn0/DR1 settings, hip-y/knee exemptions and global action penalties
are unchanged. Lift reward uses diagonal support, without a prescribed phase.
"""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.mdp.turn_lift import (
    JointActionSecondDifference, hipx_posture_relaxed_turn, terrain_diagonal_lift,
)
from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import joint_torques_l2

HIPX_TORQUE_WEIGHT = -2e-4
HIPX_SMOOTH_WEIGHT = -0.0125
LIFT_WEIGHT = 2.0
LIFT_HEIGHT = 0.025
WHEELS = ["fl_wheel", "hr_wheel", "fr_wheel", "hl_wheel"]


@configclass
class DeeproboticsM20Turn0LiftEnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.hipx_torques_l2 = RewTerm(
            func=joint_torques_l2, weight=HIPX_TORQUE_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=self.hipx_joint_names)},
        )
        self.rewards.action_smooth_l2_hipx = RewTerm(
            func=JointActionSecondDifference, weight=HIPX_SMOOTH_WEIGHT,
            params={"action_name": "joint_pos", "joint_names": list(self.hipx_joint_names)},
        )
        hipx = self.rewards.hipx_joint_pos_penalty
        hipx.func = hipx_posture_relaxed_turn
        hipx.params["turn_scale"] = 2 / 3  # inherited -3 becomes -2 only during pure turns

        sensor_names = []
        for wheel in WHEELS:
            name = f"turn_ground_{wheel}"
            sensor_names.append(name)
            setattr(self.scene, name, RayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + wheel,
                offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                ray_alignment="yaw",
                pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
                mesh_prim_paths=["/World/ground"],
                update_period=self.decimation * self.sim.dt,
                debug_vis=False,
            ))
        self.rewards.turn_terrain_lift = RewTerm(
            func=terrain_diagonal_lift, weight=LIFT_WEIGHT,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", body_names=WHEELS, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEELS, preserve_order=True),
                "height_sensor_names": sensor_names,
                "target_height": LIFT_HEIGHT,
                # M20 collision cylinders: radius 0.09 m, half width 0.027 m.
                "wheel_radius": 0.09,
                "wheel_half_width": 0.027,
            },
        )
        if self.__class__.__name__ == "DeeproboticsM20Turn0LiftEnvCfg":
            self.disable_zero_weight_rewards()
