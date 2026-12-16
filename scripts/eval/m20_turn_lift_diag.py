# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Diagnostic: does the policy lift its legs when turning, and how hard does it work the hip-x joints?

Holds one policy at a few turn-in-place and forward+turn commands on the eval flat tile and reports, over the last
5 s of a 10 s hold, for surviving envs, per leg:
  - air fraction: share of steps with wheel contact force < CONTACT_N;
  - lifts per second and mean air time (an air phase must last >= MIN_AIR_STEPS steps to count);
  - wheel clearance above its own ground height (5th percentile of wheel z over the window, flat ground):
    p95 and max, and the share of steps above 1 cm and 3 cm;
  - share of envs where that wheel ever clears 2 cm;
  - hip-y / knee time std (how much the leg swings).
Plus, pooled over the four hip-x joints: raw policy action |a| (p99, max), |target - measured| angle (p99, max) and
|applied torque| (p99, max), and the measured vx / yaw rate. Every case runs as a left (wz > 0, CCW, left legs inner)
and a right (wz < 0) turn.

Usage:
    python scripts/eval/m20_turn_lift_diag.py --checkpoint logs/rsl_rl/<exp>/<run>/model_X.pt \
        --agent_task Rough-Deeprobotics-M20-Turn0-v0 --headless
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="M20 turn leg-lift diagnostic.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--agent_task", required=True, help="Task whose runner config built the checkpoint.")
parser.add_argument("--pass", dest="eval_pass", choices=("nominal", "randomized"), default="randomized")
parser.add_argument("--envs_per_case", type=int, default=512)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", default=None, help="Default: <checkpoint dir>/eval/<stem>_turnlift_<pass>.json")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--env_task", default=None, help="Default: DR1 for randomized, vendor for nominal.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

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
CONTACT_N = 5.0  # wheel counts as airborne below this contact force
MIN_AIR_STEPS = 2  # air phases shorter than this are contact chatter, not lifts
_BASE_CASES = (  # (name, (vx, vy, |wz|)); each is run as a left (+wz) and a right (-wz) turn
    ("inplace_wz_0.5", (0.0, 0.0, 0.5)),
    ("inplace_wz_1.0", (0.0, 0.0, 1.0)),
    ("inplace_wz_2.0", (0.0, 0.0, 2.0)),
    ("arc_vx_0.5_wz_0.5", (0.5, 0.0, 0.5)),
    ("arc_vx_1.0_wz_0.5", (1.0, 0.0, 0.5)),
    ("arc_vx_1.0_wz_1.0", (1.0, 0.0, 1.0)),
)
CASES = tuple(
    (f"{name}_{side}", (vx, vy, sign * wz))
    for name, (vx, vy, wz) in _BASE_CASES
    for side, sign in (("left", 1.0), ("right", -1.0))
)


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
    return runner.get_inference_policy(device=device)


def pct(x: torch.Tensor, q: float) -> float:
    x = x.flatten().float()
    if x.numel() > 2_000_000:  # torch.quantile size limit
        x = x[torch.randperm(x.numel(), device=x.device)[:2_000_000]]
    return float(torch.quantile(x, q))


def main():
    device = args_cli.device or "cuda:0"
    ckpt = os.path.abspath(args_cli.checkpoint)
    randomize = args_cli.eval_pass == "randomized"
    env_task = args_cli.env_task or ("Rough-Deeprobotics-M20-DR1-v0" if randomize else "Rough-Deeprobotics-M20-v0")
    epc = args_cli.envs_per_case
    n_case = len(CASES)
    num_envs = n_case * epc
    total_s = SETTLE_S + HOLD_S

    env_cfg = load_cfg_from_registry(env_task, "env_cfg_entry_point")
    configure_m20_eval(env_cfg, randomize=randomize, episode_length_s=total_s + 10.0)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = device

    clip = load_cfg_from_registry(args_cli.agent_task, args_cli.agent).clip_actions
    env = RslRlVecEnvWrapper(gym.make(env_task, cfg=env_cfg), clip_actions=clip)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    sensor = uenv.scene.sensors["contact_forces"]
    dt = uenv.step_dt
    T = int(round(total_s / dt))
    settle = int(round(SETTLE_S / dt))
    win0 = T - int(round(WINDOW_S / dt))

    group = torch.arange(num_envs, device=device) // epc
    schedule = torch.zeros(n_case, T + 1, 3, device=device)
    for i, (_, cmd) in enumerate(CASES):
        schedule[i, settle:T] = torch.tensor(cmd, device=device)
    terrain = uenv.scene.terrain
    col = EVAL_TERRAIN_COLUMNS["flat"]
    terrain.env_origins[:] = terrain.terrain_origins[EVAL_START_ROW, col]
    terrain.terrain_levels[:] = EVAL_START_ROW
    terrain.terrain_types[:] = col
    uenv.eval_spawn_yaw = torch.zeros(num_envs, device=device)
    uenv.command_manager.get_term("base_velocity").set_schedule(group, schedule)

    policy = load_policy(ckpt, env, args_cli.agent_task, device)

    jn = list(robot.joint_names)
    hipx = [jn.index(f"{leg}_hipx_joint") for leg in LEGS]
    hipy = [jn.index(f"{leg}_hipy_joint") for leg in LEGS]
    knee = [jn.index(f"{leg}_knee_joint") for leg in LEGS]
    bn = list(robot.body_names)
    wheel_body = [bn.index(f"{leg}_wheel") for leg in LEGS]
    sbn = list(sensor.body_names)
    wheel_sensor = [sbn.index(f"{leg}_wheel") for leg in LEGS]
    # raw-action columns of the hip-x joints inside the joint_pos action term (first term, leg joints in order)
    pos_term = uenv.action_manager.get_term("joint_pos")
    term_joints = list(pos_term._joint_names)
    hipx_act = [term_joints.index(f"{leg}_hipx_joint") for leg in LEGS]
    assert list(uenv.action_manager.active_terms)[0] == "joint_pos", uenv.action_manager.active_terms

    n_win = T - win0
    air = torch.zeros(n_win, num_envs, 4, dtype=torch.bool, device=device)
    wz_ = torch.zeros(n_win, num_envs, 4, device=device)  # wheel world z
    legdev = torch.zeros(n_win, num_envs, 2, 4, device=device)  # (hipy, knee) position
    hx_act = torch.zeros(n_win, num_envs, 4, device=device)
    hx_err = torch.zeros(n_win, num_envs, 4, device=device)
    hx_tau = torch.zeros(n_win, num_envs, 4, device=device)
    vel = torch.zeros(n_win, num_envs, 2, device=device)  # vx, wz
    fell = torch.zeros(num_envs, dtype=torch.bool, device=device)

    obs, _ = env.reset()
    with torch.inference_mode():
        for k in range(T):
            obs, _, _, _ = env.step(policy(obs))
            fell |= uenv.termination_manager.terminated
            if k >= win0:
                i = k - win0
                f = sensor.data.net_forces_w[:, wheel_sensor].norm(dim=-1)
                air[i] = f < CONTACT_N
                wz_[i] = robot.data.body_pos_w[:, wheel_body, 2]
                legdev[i, :, 0] = robot.data.joint_pos[:, hipy]
                legdev[i, :, 1] = robot.data.joint_pos[:, knee]
                hx_act[i] = uenv.action_manager.action[:, hipx_act].abs()
                hx_err[i] = (robot.data.joint_pos_target[:, hipx] - robot.data.joint_pos[:, hipx]).abs()
                hx_tau[i] = robot.data.applied_torque[:, hipx].abs()
                vel[i, :, 0] = robot.data.root_lin_vel_b[:, 0]
                vel[i, :, 1] = robot.data.root_ang_vel_b[:, 2]

    # wheel clearance above its own ground level (flat tile): 5th percentile of z over the window per env and leg
    ground = torch.quantile(wz_, 0.05, dim=0)
    clear = (wz_ - ground).clamp(min=0.0)

    # lift events: air phases of >= MIN_AIR_STEPS steps
    a = air.float()
    starts = torch.zeros_like(a)
    starts[1:] = (a[1:] > 0) & (a[:-1] == 0)
    # drop air phases that are too short: a phase is long enough if the next MIN_AIR_STEPS-1 steps are also air
    long_start = starts.clone()
    for s in range(1, MIN_AIR_STEPS):
        nxt = torch.zeros_like(a)
        nxt[:-s] = a[s:]
        long_start *= nxt
    events = long_start.sum(0)  # env, leg

    res = {"checkpoint": ckpt, "agent_task": args_cli.agent_task, "pass": args_cli.eval_pass, "env_task": env_task,
           "envs_per_case": epc, "window_s": WINDOW_S, "contact_N": CONTACT_N, "cases": {}}
    for i, (name, cmd) in enumerate(CASES):
        ids = torch.nonzero((group == i) & ~fell).squeeze(-1)
        d = {"cmd": {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2]}, "n_survived": int(len(ids)),
             "vx_mean": float(vel[:, ids, 0].mean()), "wz_mean": float(vel[:, ids, 1].mean()), "legs": {}}
        for j, leg in enumerate(LEGS):
            air_steps = air[:, ids, j].float().sum(0)
            ev = events[ids, j]
            c = clear[:, ids, j]
            d["legs"][leg] = {
                "air_frac": float(air[:, ids, j].float().mean()),
                "lifts_per_s": float(ev.mean() / WINDOW_S),
                "mean_air_time_s": float(air_steps.sum() * dt / ev.sum().clamp(min=1)),
                "clear_p95_cm": 100 * pct(c, 0.95),
                "clear_max_cm": 100 * float(c.max()),
                "frac_steps_clear_gt_1cm": float((c > 0.01).float().mean()),
                "frac_steps_clear_gt_3cm": float((c > 0.03).float().mean()),
                "frac_envs_ever_clear_2cm": float((c.max(0).values > 0.02).float().mean()),
                "hipy_time_std": float(legdev[:, ids, 0, j].std(0).mean()),
                "knee_time_std": float(legdev[:, ids, 1, j].std(0).mean()),
            }
        d["hipx"] = {
            "raw_action_p99": pct(hx_act[:, ids], 0.99), "raw_action_max": float(hx_act[:, ids].max()),
            "target_err_p99_rad": pct(hx_err[:, ids], 0.99), "target_err_max_rad": float(hx_err[:, ids].max()),
            "torque_p99_Nm": pct(hx_tau[:, ids], 0.99), "torque_max_Nm": float(hx_tau[:, ids].max()),
        }
        res["cases"][name] = d

    out = args_cli.output or os.path.join(
        os.path.dirname(ckpt), "eval", f"{Path(ckpt).stem}_turnlift_{args_cli.eval_pass}.json"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== Turn leg-lift diagnostic: {ckpt} ({args_cli.eval_pass}) ===")
    for name, d in res["cases"].items():
        h = d["hipx"]
        print(f"\n{name}  survived {d['n_survived']}  vx {d['vx_mean']:+.2f}  wz {d['wz_mean']:+.2f}")
        print("  leg  air%   lifts/s  air_t   clr_p95  clr_max  >1cm%  >3cm%  envs>2cm  hipy_std knee_std")
        for leg, L in d["legs"].items():
            print(f"  {leg}  {100*L['air_frac']:5.1f}  {L['lifts_per_s']:6.2f}  {L['mean_air_time_s']:5.2f}s"
                  f"  {L['clear_p95_cm']:5.1f}cm  {L['clear_max_cm']:5.1f}cm  {100*L['frac_steps_clear_gt_1cm']:5.1f}"
                  f"  {100*L['frac_steps_clear_gt_3cm']:5.1f}  {100*L['frac_envs_ever_clear_2cm']:6.1f}%"
                  f"   {L['hipy_time_std']:.3f}    {L['knee_time_std']:.3f}")
        print(f"  hipx |raw a| p99 {h['raw_action_p99']:.2f} max {h['raw_action_max']:.2f} | "
              f"|target-pos| p99 {h['target_err_p99_rad']:.3f} max {h['target_err_max_rad']:.3f} rad | "
              f"|tau| p99 {h['torque_p99_Nm']:.1f} max {h['torque_max_Nm']:.1f} N*m")
    print(f"\n[INFO] Wrote {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
