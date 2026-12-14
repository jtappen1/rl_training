# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Diagnostic: leg stagger (scissor stance) while driving straight on flat ground.

Drives one policy straight at a few forward speeds (plus a 0 m/s baseline) on the eval flat tile and reports, over
the last 5 s of a 10 s hold, for surviving envs:
  - per-leg mean hip-y / knee deviation from the default pose (rad) and its std over time (gait vs static offset);
  - per-leg mean wheel x position in the base frame (m), and the fore-aft stagger between legs:
      lateral  : fl - fr (front axle), hl - hr (hind axle)   -> left/right scissor
      same side: fl - hl, fr - hr, relative to the 0 m/s stance -> front/hind spread on one side
  - the fraction of envs where the left wheel is ahead of the right one (is the stagger always the same side?).

Usage:
    python scripts/eval/m20_stagger_diag.py --checkpoint logs/rsl_rl/<exp>/<run>/model_X.pt \
        --agent_task Rough-Deeprobotics-M20-Turn0Lift-v0 --headless
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="M20 leg-stagger diagnostic.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--agent_task", required=True, help="Task whose runner config built the checkpoint.")
parser.add_argument("--pass", dest="eval_pass", choices=("nominal", "randomized"), default="randomized")
parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 1.0, 1.5, 2.0])
parser.add_argument("--envs_per_case", type=int, default=512)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", default=None, help="Default: <checkpoint dir>/eval/<stem>_stagger_<pass>.json")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument(
    "--env_task",
    default=None,
    help="Env config to simulate in (default: DR1 for randomized, vendor for nominal). Its reward terms are logged.",
)
parser.add_argument(
    "--extra_reward_tasks",
    nargs="*",
    default=[],
    help="Tasks whose reward terms missing from --env_task are added (logged only; rewards do not affect dynamics).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import rl_training.tasks  # noqa: E402, F401
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.eval_env_cfg import (  # noqa: E402
    EVAL_START_ROW,
    EVAL_TERRAIN_COLUMNS,
    configure_m20_eval,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reinforcement_learning", "rsl_rl"))
import cli_args  # noqa: E402

SETTLE_S, HOLD_S, WINDOW_S = 2.0, 10.0, 5.0
LEGS = ("fl", "fr", "hl", "hr")


def load_policy(path, env, task, device):
    import importlib.metadata as metadata

    from packaging import version
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_cfg_from_registry(task, args_cli.agent)
    agent_cfg.device = device
    train_cfg = agent_cfg.to_dict()
    if version.parse(metadata.version("rsl-rl-lib")) >= version.parse("5.0.0"):
        train_cfg = cli_args.convert_rsl_rl_cfg_dict(train_cfg)
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    runner.load(path)
    return runner.get_inference_policy(device=device), agent_cfg.clip_actions


def main():
    device = args_cli.device or "cuda:0"
    ckpt = os.path.abspath(args_cli.checkpoint)
    randomize = args_cli.eval_pass == "randomized"
    env_task = args_cli.env_task or ("Rough-Deeprobotics-M20-DR1-v0" if randomize else "Rough-Deeprobotics-M20-v0")
    speeds = args_cli.speeds
    epc = args_cli.envs_per_case
    n_case = len(speeds)
    num_envs = n_case * epc
    total_s = SETTLE_S + HOLD_S

    env_cfg = load_cfg_from_registry(env_task, "env_cfg_entry_point")
    for extra in args_cli.extra_reward_tasks:
        extra_cfg = load_cfg_from_registry(extra, "env_cfg_entry_point")
        for name, term in vars(extra_cfg.rewards).items():
            if term is not None and not callable(term) and getattr(env_cfg.rewards, name, None) is None:
                setattr(env_cfg.rewards, name, term)
                print(f"[INFO] added reward term '{name}' (weight {term.weight}) from {extra}")
    # configure_m20_eval strips every reward term (not needed for the eval suite); keep them here for logging
    reward_terms = {n: t for n, t in vars(env_cfg.rewards).items() if t is not None and not callable(t)}
    configure_m20_eval(env_cfg, randomize=randomize, episode_length_s=total_s + 10.0)
    for n, t in reward_terms.items():
        setattr(env_cfg.rewards, n, t)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = device

    clip = load_cfg_from_registry(args_cli.agent_task, args_cli.agent).clip_actions
    env = RslRlVecEnvWrapper(gym.make(env_task, cfg=env_cfg), clip_actions=clip)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    dt = uenv.step_dt
    T = int(round(total_s / dt))
    settle = int(round(SETTLE_S / dt))
    win0 = T - int(round(WINDOW_S / dt))

    group = torch.arange(num_envs, device=device) // epc
    schedule = torch.zeros(n_case, T + 1, 3, device=device)
    for i, v in enumerate(speeds):
        schedule[i, settle:T, 0] = v
    terrain = uenv.scene.terrain
    col = EVAL_TERRAIN_COLUMNS["flat"]
    terrain.env_origins[:] = terrain.terrain_origins[EVAL_START_ROW, col]
    terrain.terrain_levels[:] = EVAL_START_ROW
    terrain.terrain_types[:] = col
    uenv.eval_spawn_yaw = torch.zeros(num_envs, device=device)
    uenv.command_manager.get_term("base_velocity").set_schedule(group, schedule)

    policy, _ = load_policy(ckpt, env, args_cli.agent_task, device)

    jn = list(robot.joint_names)
    hipy = [jn.index(next(n for n in jn if n.startswith(f"{leg}_hipy"))) for leg in LEGS]
    knee = [jn.index(next(n for n in jn if n.startswith(f"{leg}_knee"))) for leg in LEGS]
    bn = list(robot.body_names)
    wheel = [bn.index(next(n for n in bn if n.startswith(f"{leg}_") and n.endswith("wheel"))) for leg in LEGS]

    n_win = T - win0
    dev_log = torch.zeros(n_win, num_envs, 2, 4, device=device)  # [t, env, (hipy, knee), leg]
    wx_log = torch.zeros(n_win, num_envs, 4, device=device)  # wheel x in base frame
    vx_log = torch.zeros(n_win, num_envs, device=device)
    fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
    rm = uenv.reward_manager
    term_names = list(rm.active_terms)
    rew_sum = torch.zeros(num_envs, len(term_names), device=device)  # weighted per-second rate, summed over window

    # gait_level scales most penalties; pin it at its saturated training value so terms read as in late training
    import rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards as mdp_rewards

    obs, _ = env.reset()
    with torch.inference_mode():
        for k in range(T):
            mdp_rewards.gait_level = 1.0
            obs, _, _, _ = env.step(policy(obs))
            fell |= uenv.termination_manager.terminated
            if k >= win0:
                i = k - win0
                dev = robot.data.joint_pos - robot.data.default_joint_pos
                dev_log[i, :, 0] = dev[:, hipy]
                dev_log[i, :, 1] = dev[:, knee]
                rel = robot.data.body_pos_w[:, wheel] - robot.data.root_pos_w[:, None]
                q = robot.data.root_quat_w[:, None].expand(-1, 4, -1)
                wx_log[i] = quat_apply_inverse(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(num_envs, 4, 3)[..., 0]
                vx_log[i] = robot.data.root_lin_vel_b[:, 0]
                rew_sum += rm._step_reward

    dev_mean = dev_log.mean(0)  # env, 2, 4
    dev_std = dev_log.std(0)
    wx_mean = wx_log.mean(0)  # env, 4
    res = {"checkpoint": ckpt, "pass": args_cli.eval_pass, "env_task": env_task,
           "extra_reward_tasks": args_cli.extra_reward_tasks, "gait_level": 1.0,
           "envs_per_case": epc, "window_s": WINDOW_S, "speeds": {}}
    base_wx = None
    for i, v in enumerate(speeds):
        ids = torch.nonzero((group == i) & ~fell).squeeze(-1)
        wx = wx_mean[ids]
        if base_wx is None and v == 0.0:
            base_wx = wx.mean(0)
        lat_f = wx[:, 0] - wx[:, 1]
        lat_h = wx[:, 2] - wx[:, 3]
        d = {
            "n_survived": int(len(ids)),
            "vx_mean": float(vx_log[:, ids].mean()),
            "hipy_dev_mean": {leg: float(dev_mean[ids, 0, j].mean()) for j, leg in enumerate(LEGS)},
            "knee_dev_mean": {leg: float(dev_mean[ids, 1, j].mean()) for j, leg in enumerate(LEGS)},
            "hipy_dev_time_std": {leg: float(dev_std[ids, 0, j].mean()) for j, leg in enumerate(LEGS)},
            "knee_dev_time_std": {leg: float(dev_std[ids, 1, j].mean()) for j, leg in enumerate(LEGS)},
            "wheel_x_mean": {leg: float(wx[:, j].mean()) for j, leg in enumerate(LEGS)},
            "lateral_front_fl_minus_fr": {"mean": float(lat_f.mean()), "mean_abs": float(lat_f.abs().mean()),
                                          "frac_left_ahead": float((lat_f > 0).float().mean())},
            "lateral_hind_hl_minus_hr": {"mean": float(lat_h.mean()), "mean_abs": float(lat_h.abs().mean()),
                                         "frac_left_ahead": float((lat_h > 0).float().mean())},
        }
        d["reward_rate_per_s"] = {n: float(rew_sum[ids, j].mean() / n_win) for j, n in enumerate(term_names)}
        if base_wx is not None:
            d["wheel_x_shift_vs_0mps"] = {leg: float(wx[:, j].mean() - base_wx[j]) for j, leg in enumerate(LEGS)}
        res["speeds"][f"{v:.2f}"] = d

    out = args_cli.output or os.path.join(os.path.dirname(ckpt), "eval", f"{Path(ckpt).stem}_stagger_{args_cli.eval_pass}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== Stagger diagnostic: {ckpt} ({args_cli.eval_pass}) ===")
    for v, d in res["speeds"].items():
        lf, lh = d["lateral_front_fl_minus_fr"], d["lateral_hind_hl_minus_hr"]
        print(f"\nvx_cmd {v}  survived {d['n_survived']}  vx {d['vx_mean']:.2f}")
        print("  leg   hipy_dev  knee_dev  hipy_std  knee_std  wheel_x  x_shift_vs_0")
        for leg in LEGS:
            sh = d.get("wheel_x_shift_vs_0mps", {}).get(leg, float("nan"))
            print(f"  {leg}   {d['hipy_dev_mean'][leg]:+.3f}    {d['knee_dev_mean'][leg]:+.3f}    "
                  f"{d['hipy_dev_time_std'][leg]:.3f}     {d['knee_dev_time_std'][leg]:.3f}     "
                  f"{d['wheel_x_mean'][leg]:+.3f}   {sh:+.3f}")
        print(f"  front axle fl-fr: mean {lf['mean']:+.3f} m, mean|.| {lf['mean_abs']:.3f} m, left ahead {lf['frac_left_ahead']:.0%}")
        print(f"  hind  axle hl-hr: mean {lh['mean']:+.3f} m, mean|.| {lh['mean_abs']:.3f} m, left ahead {lh['frac_left_ahead']:.0%}")
    print(f"\n[INFO] Wrote {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
