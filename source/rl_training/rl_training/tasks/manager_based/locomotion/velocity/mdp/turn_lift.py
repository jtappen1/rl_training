"""Rewards for the M20 Turn0Lift experiment; existing reward implementations stay unchanged."""
from __future__ import annotations

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .rewards import (
    _get_action_term_slice,
    get_gait_level_tensor,
    joint_pos_penalty_except_turn_side_cmd,
)


class JointActionSecondDifference(ManagerTermBase):
    """Second differences of selected raw actions, with per-environment reset history."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        name = cfg.params["action_name"]
        names = cfg.params["joint_names"]
        term_names = list(env.action_manager.get_term(name)._joint_names)
        if not names or any(n not in term_names for n in names):
            raise ValueError(f"Invalid joints for action term {name}: {names}")
        start = _get_action_term_slice(env, name).start
        self.indices = [start + term_names.index(n) for n in names]
        self.previous = torch.zeros(env.num_envs, len(names), device=env.device)
        self.previous_previous = torch.zeros_like(self.previous)
        self.samples = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0
        self.previous_previous[ids] = 0
        self.samples[ids] = 0

    def __call__(self, env, action_name, joint_names):
        current = env.action_manager.action[:, self.indices]
        difference = current - 2 * self.previous + self.previous_previous
        cost = difference.square().sum(dim=1) * (self.samples >= 2)
        self.previous_previous.copy_(self.previous)
        self.previous.copy_(current)
        self.samples.add_(1).clamp_(max=2)
        return cost * get_gait_level_tensor(env)


def hipx_posture_relaxed_turn(
    env, command_name, asset_cfg, stand_still_scale, velocity_threshold,
    command_threshold, ang_cmd_threshold=1e9, y_cmd_threshold=0.1,
    xy_norm_max=0.1, xz_norm_max=0.3, turn_scale=2/3,
    turn_ang_threshold=0.1, turn_lin_threshold=0.1,
):
    """Preserve Cmd1's lateral exemption; scale posture cost only in pure turns."""
    cost = joint_pos_penalty_except_turn_side_cmd(
        env, command_name, asset_cfg, stand_still_scale, velocity_threshold,
        command_threshold, ang_cmd_threshold, y_cmd_threshold, xy_norm_max, xz_norm_max,
    )
    cmd = env.command_manager.get_command(command_name)
    turning = (cmd[:, 2].abs() > turn_ang_threshold) & (cmd[:, :2].norm(dim=1) < turn_lin_threshold)
    return cost * torch.where(turning, turn_scale, 1.0)


def terrain_diagonal_lift(
    env, command_name, asset_cfg, sensor_cfg, height_sensor_names,
    target_height=0.025, wheel_radius=0.09, wheel_half_width=0.027,
    lin_threshold=0.1, ang_threshold=0.1, max_air_time=0.3, pair_score="min",
):
    """Brief diagonal lift with local terrain clearance, ordered FL, HR, FR, HL.

    One pair must support the body and the other must be airborne. Reward peaks
    at the clearance target and falls above it; long held lifts earn nothing.
    Ground rays sample directly below wheel centers (a local-height approximation
    at terrain edges). Cylinder vertical extent accounts for wheel tilt and width.

    ``pair_score`` "min" scores a pair by its lower wheel. "mean" averages the two,
    so one lifted wheel of a pair earns up to half (the other pair must be grounded).
    """
    if pair_score not in ("min", "mean"):
        raise ValueError(f"pair_score must be 'min' or 'mean', got {pair_score!r}")
    robot = env.scene[asset_cfg.name]
    contact = env.scene.sensors[sensor_cfg.name].data
    grounded = contact.current_contact_time[:, sensor_cfg.body_ids] > 0
    air_time = contact.current_air_time[:, sensor_cfg.body_ids]
    ground = torch.stack([
        env.scene.sensors[name].data.ray_hits_w[:, 0, 2] for name in height_sensor_names
    ], dim=1)
    valid = torch.isfinite(ground)
    ground = torch.where(valid, ground, torch.zeros_like(ground))
    quat = robot.data.body_quat_w[:, asset_cfg.body_ids]
    axle = torch.zeros_like(robot.data.body_pos_w[:, asset_cfg.body_ids])
    axle[..., 1] = 1
    axle_z = quat_apply(quat, axle)[..., 2].abs().clamp(max=1)
    extent = wheel_radius * torch.sqrt((1 - axle_z.square()).clamp(min=0)) + wheel_half_width * axle_z
    clearance = robot.data.body_pos_w[:, asset_cfg.body_ids, 2] - ground - extent
    # Ramp up to target, then penalize excess height instead of rewarding hopping.
    score = (clearance / target_height).clamp(0, 1)
    score *= torch.exp(-((clearance - target_height).clamp(min=0) / 0.015).square())
    eligible = valid & ~grounded & (air_time > 0) & (air_time <= max_air_time)
    score *= eligible
    if pair_score == "min":
        a_score, b_score = score[:, :2].min(dim=1).values, score[:, 2:].min(dim=1).values
    else:
        a_score, b_score = score[:, :2].mean(dim=1), score[:, 2:].mean(dim=1)
    a_lift = a_score * grounded[:, 2:].all(dim=1)
    b_lift = b_score * grounded[:, :2].all(dim=1)
    cmd = env.command_manager.get_command(command_name)
    gate = (cmd[:, :2].norm(dim=1) < lin_threshold) & (cmd[:, 2].abs() > ang_threshold)
    return torch.maximum(a_lift, b_lift) * gate * get_gait_level_tensor(env)


def _wheel_ground(env, height_sensor_names):
    """Ground height under each wheel (N, W), and per env whether every ray hit."""
    ground = torch.stack([
        env.scene.sensors[name].data.ray_hits_w[:, 0, 2] for name in height_sensor_names
    ], dim=1)
    valid = torch.isfinite(ground).all(dim=1)
    return torch.where(valid.unsqueeze(1), ground, torch.zeros_like(ground)), valid


def _uneven_relief(ground, threshold, scale):
    """``scale`` where the ground under the wheels differs by more than ``threshold`` (stairs, steps), else 1."""
    uneven = ground.amax(dim=1) - ground.amin(dim=1) > threshold
    return torch.where(uneven, scale, 1.0)


def base_height_above_wheels_l2(
    env, target_height, height_sensor_names, asset_cfg, deadband=0.0, uneven_threshold=float("inf"), uneven_scale=1.0,
):
    """Squared error (m^2) of base height above the mean ground height under the four wheels.

    Free within +-deadband of the target; beyond it, only the excess counts.

    Not scaled by gait_level: that drops near zero early in training, when nothing else
    holds the body up once the posture penalties are off. Envs with a missing ray cost nothing.
    """
    ground, valid = _wheel_ground(env, height_sensor_names)
    error = env.scene[asset_cfg.name].data.root_pos_w[:, 2] - ground.mean(dim=1) - target_height
    error = (error.abs() - deadband).clamp(min=0)
    return error.square() * valid * _uneven_relief(ground, uneven_threshold, uneven_scale)


def stand_still_all_commands_l1(env, command_name, asset_cfg, command_threshold=0.06):
    """Joint deviation from default (L1), only when vx, vy and yaw commands are all near zero.

    Isaac Lab's stand_still_joint_deviation_l1 ignores yaw, so it also penalizes turning in place.
    """
    data = env.scene[asset_cfg.name].data
    deviation = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    standing = env.command_manager.get_command(command_name)[:, :3].norm(dim=1) < command_threshold
    return deviation.abs().sum(dim=1) * standing


def _wheel_offset(env, asset_cfg, nominal_xy):
    """Horizontal offset (N, W, 2) of each wheel from ``nominal_xy``, in the base frame."""
    data = env.scene[asset_cfg.name].data
    offset = data.body_pos_w[:, asset_cfg.body_ids] - data.root_pos_w[:, None]
    quat = data.root_quat_w[:, None].expand(-1, offset.shape[1], -1)
    xy = quat_apply_inverse(quat.reshape(-1, 4), offset.reshape(-1, 3)).view_as(offset)[..., :2]
    return xy - torch.tensor(nominal_xy, device=xy.device, dtype=xy.dtype)


def _turning_in_place(env, command_name, lin_threshold=0.1, ang_threshold=0.1):
    """(N,) True where the command is a turn in place (same gate as ``terrain_diagonal_lift``)."""
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :2].norm(dim=1) < lin_threshold) & (cmd[:, 2].abs() > ang_threshold)


def wheel_footprint_l2(
    env, asset_cfg, nominal_xy, deadband, height_sensor_names=None, uneven_threshold=float("inf"), uneven_scale=1.0,
    command_name=None, turn_extra_sideways=0.0,
):
    """Squared horizontal distance (m^2) of each wheel from its default place under the body, summed.

    Measured in the base frame. Free within ``deadband`` so the robot can step; beyond it, only the
    excess counts. One number is a circle; a pair is separate (forward, sideways) limits.
    ``nominal_xy`` follows the body order of ``asset_cfg`` (use preserve_order=True).
    With a (forward, sideways) pair and ``command_name``, turns in place get ``turn_extra_sideways`` more sideways room.
    """
    error = _wheel_offset(env, asset_cfg, nominal_xy)
    if isinstance(deadband, (int, float)):
        excess = (error.norm(dim=-1, keepdim=True) - deadband).clamp(min=0)
    else:
        band = torch.tensor(deadband, device=error.device, dtype=error.dtype).repeat(error.shape[0], 1)
        if command_name is not None and turn_extra_sideways:
            band[:, 1] += turn_extra_sideways * _turning_in_place(env, command_name)
        excess = (error.abs() - band[:, None]).clamp(min=0)
    cost = excess.square().sum(dim=(1, 2))
    if height_sensor_names is not None:
        cost = cost * _uneven_relief(_wheel_ground(env, height_sensor_names)[0], uneven_threshold, uneven_scale)
    return cost


def wheel_sideways_l1(
    env, asset_cfg, nominal_xy, limit, height_sensor_names=None, uneven_threshold=float("inf"), uneven_scale=1.0,
    command_name=None, turn_extra=0.0, outward_limit=None,
):
    """Sideways distance (m) of each wheel past ``limit`` from its default place, in or out, summed.

    Linear, so it bites right past the limit, where the squared footprint cost is still close to zero.
    With ``command_name``, turns in place get a limit ``turn_extra`` wider.
    With ``outward_limit``, wheels moving away from the body's center line use ``outward_limit`` instead, and
    ``limit`` (with ``turn_extra``) applies only inward.
    """
    lim = torch.full((env.num_envs, 1), float(limit), device=env.device)
    if command_name is not None and turn_extra:
        lim = lim + turn_extra * _turning_in_place(env, command_name)[:, None]
    sideways = _wheel_offset(env, asset_cfg, nominal_xy)[..., 1]
    if outward_limit is None:
        cost = (sideways.abs() - lim).clamp(min=0).sum(dim=1)
    else:
        outward = sideways * torch.tensor(nominal_xy, device=env.device)[:, 1].sign()
        cost = ((outward - outward_limit).clamp(min=0) + (-outward - lim).clamp(min=0)).sum(dim=1)
    if height_sensor_names is not None:
        cost = cost * _uneven_relief(_wheel_ground(env, height_sensor_names)[0], uneven_threshold, uneven_scale)
    return cost


def stand_still_wheels_outward_l1(env, command_name, asset_cfg, nominal_xy, deadband=0.01, command_threshold=0.06):
    """Distance (m) of each wheel outward of its default place, summed, only when every command is near zero.

    Wheels inward of their default place cost nothing. Outward is away from the body's center line.
    """
    side = torch.tensor(nominal_xy, device=env.device)[:, 1].sign()
    outward = _wheel_offset(env, asset_cfg, nominal_xy)[..., 1] * side
    standing = env.command_manager.get_command(command_name)[:, :3].norm(dim=1) < command_threshold
    return (outward - deadband).clamp(min=0).sum(dim=1) * standing


class WheelLandingSpeed(ManagerTermBase):
    """Squared downward speed (m^2/s^2) above ``speed_threshold`` of each wheel as it lands, summed.

    Uses the speed one step before contact. ``foot_impact_velocity`` reads it after contact has already
    stopped the wheel, which on the M20 keeps only about 5 % of the cost.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros(env.num_envs, len(cfg.params["asset_cfg"].body_ids), device=env.device)

    def reset(self, env_ids=None):
        self.previous[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, sensor_cfg, asset_cfg, speed_threshold=0.1):
        landed = env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
        excess = (self.previous - speed_threshold).clamp(min=0)
        self.previous[:] = -env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
        return (excess.square() * landed).sum(dim=1) * get_gait_level_tensor(env)
