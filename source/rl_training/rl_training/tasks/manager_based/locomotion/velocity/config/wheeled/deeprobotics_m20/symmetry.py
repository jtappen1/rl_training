"""Left/right mirror of M20 observations and actions, for RSL-RL symmetry data augmentation.

Each PPO batch is trained on twice: as recorded and mirrored left-to-right, so a left turn also teaches the matching
right turn. The mirror swaps the left and right legs (fl<->fr, hl<->hr) and negates the hip-x angles. Hip-y, knee and
wheel joints keep their sign: on the M20 both sides use the same axes (hip-x -x, the rest -y), so the same
angle on the mirrored leg is the mirrored pose. Body vectors flip their y part (velocity, gravity) or their x and z
parts (angular velocity); commands flip vy and wz. The height scan is reordered by matching each ray with its
mirror image across the body's x axis.

The swap tables are built once from the environment's own joint names and ray positions, so a change of joint
order or of the scan grid cannot silently produce a wrong mirror; an observation term it does not know raises.
"""
from __future__ import annotations

import torch

__all__ = ["compute_symmetric_states", "mirror_tables"]

_VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
_SIDE_SWAP = {"fl": "fr", "fr": "fl", "hl": "hr", "hr": "hl"}


def _mirror_joint(name: str) -> tuple[str, float]:
    leg, rest = name.split("_", 1)
    return f"{_SIDE_SWAP[leg]}_{rest}", (-1.0 if rest.startswith("hipx") else 1.0)


def _joint_perm(names: list[str]) -> tuple[list[int], list[float]]:
    perm, signs = [], []
    for n in names:
        m, s = _mirror_joint(n)
        perm.append(names.index(m))
        signs.append(s)
    return perm, signs


def _action_names(env) -> list[str]:
    names = []
    for term in env.action_manager._terms.values():
        names += list(term._joint_names)
    return names


def _ray_perm(env, sensor_name: str) -> list[int]:
    starts = env.scene.sensors[sensor_name].ray_starts[0, :, :2]
    target = starts * torch.tensor([1.0, -1.0], device=starts.device)
    dist = (target[:, None] - starts[None]).norm(dim=-1)
    best = dist.min(dim=1)
    if best.values.max() > 1e-4:
        raise ValueError(f"{sensor_name} grid is not symmetric about the body x axis")
    return best.indices.tolist()


def _group_table(env, group: str) -> tuple[torch.Tensor, torch.Tensor]:
    om = env.observation_manager
    robot = env.scene["robot"]
    perm, signs, start = [], [], 0
    for name, dims, cfg in zip(om.active_terms[group], om.group_obs_term_dim[group], om._group_obs_term_cfgs[group]):
        n = dims[0]
        if name in _VECTOR_SIGNS and n == 3:
            p, s = [0, 1, 2], list(_VECTOR_SIGNS[name])
        elif name in ("joint_pos", "joint_vel"):
            ids = cfg.params["asset_cfg"].joint_ids
            names = list(robot.joint_names) if isinstance(ids, slice) else [robot.joint_names[i] for i in ids]
            p, s = _joint_perm(names)
        elif name == "actions":
            p, s = _joint_perm(_action_names(env))
        elif name == "height_scan":
            p, s = _ray_perm(env, cfg.params["sensor_cfg"].name), [1.0] * n
        else:
            raise KeyError(f"no mirror rule for observation term {group}/{name}")
        if len(p) != n:
            raise ValueError(f"{group}/{name}: {n} values but mirror rule has {len(p)}")
        perm += [start + i for i in p]
        signs += s
        start += n
    dev = env.device
    return torch.tensor(perm, device=dev), torch.tensor(signs, device=dev)


def mirror_tables(env) -> dict:
    """Index permutation and signs per observation group, plus ``"_actions"``. Cached on the env."""
    tables = getattr(env, "_m20_mirror_tables", None)
    if tables is None:
        tables = {g: _group_table(env, g) for g in env.observation_manager.active_terms}
        p, s = _joint_perm(_action_names(env))
        tables["_actions"] = (torch.tensor(p, device=env.device), torch.tensor(s, device=env.device))
        env._m20_mirror_tables = tables
    return tables


def _apply(x: torch.Tensor, table) -> torch.Tensor:
    perm, signs = table
    return x[..., perm] * signs


@torch.no_grad()
def compute_symmetric_states(env, obs=None, actions=None):
    """Return the batch followed by its left/right mirror (batch size doubled), for observations and actions."""
    env = env.unwrapped
    tables = mirror_tables(env)
    obs_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for key in obs.keys():
            obs_aug[key][n:] = _apply(obs[key], tables[key])
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, _apply(actions, tables["_actions"])], dim=0)
    return obs_aug, actions_aug
