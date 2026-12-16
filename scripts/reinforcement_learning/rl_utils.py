# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import torch

import isaaclab.utils.math as math_utils


def camera_follow(env):
    if not hasattr(camera_follow, "smooth_camera_positions"):
        camera_follow.smooth_camera_positions = []
    robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[0]
    robot_quat = env.unwrapped.scene["robot"].data.root_quat_w[0]
    camera_offset = torch.tensor([-0.0, 1.4, 0.15], dtype=torch.float32, device=env.device)
    camera_pos = math_utils.transform_points(
        camera_offset.unsqueeze(0), pos=robot_pos.unsqueeze(0), quat=robot_quat.unsqueeze(0)
    ).squeeze(0)
    # camera_pos[2] = torch.clamp(camera_pos[2], min=0.1)
    window_size = 50
    camera_follow.smooth_camera_positions.append(camera_pos)
    if len(camera_follow.smooth_camera_positions) > window_size:
        camera_follow.smooth_camera_positions.pop(0)
    smooth_camera_pos = torch.mean(torch.stack(camera_follow.smooth_camera_positions), dim=0)
    env.unwrapped.viewport_camera_controller.set_view_env_index(env_index=0)
    env.unwrapped.viewport_camera_controller.update_view_location(
        eye=smooth_camera_pos.cpu().numpy(), lookat=robot_pos.cpu().numpy()
    )


class VelocityPanel:
    """On-screen table of commanded vs. actual base velocity (body frame) and the tracking error, for env 0.

    Rows: vx, vy, vz (m/s) and wx, wy, wz (rad/s). The policy only takes (vx, vy, wz) commands, so the commanded
    vz, wx, wy are 0. Error = actual - commanded. The last column is the mean |error| over ``avg_window_s``, since
    the instantaneous value is noisy.
    """

    ROWS = (("vx", "m/s"), ("vy", "m/s"), ("vz", "m/s"), ("wx", "rad/s"), ("wy", "rad/s"), ("wz", "rad/s"))
    COLS = ("cmd", "actual", "error", "|err| avg")
    _CMD_INDEX = {"vx": 0, "vy": 1, "wz": 2}  # command layout (vx, vy, wz)

    def __init__(self, dt: float, avg_window_s: float = 1.0):
        import omni.ui as ui  # needs a running Kit app

        from collections import deque

        self._hist = deque(maxlen=max(1, round(avg_window_s / dt)))
        self._labels = {}
        self.window = ui.Window("Velocity tracking (body frame)", width=420, height=230)
        with self.window.frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=20):
                    ui.Label("", width=90)
                    for c in self.COLS[:-1]:
                        ui.Label(c, width=75)
                    ui.Label(f"|err| avg {avg_window_s:g}s", width=90)
                for name, unit in self.ROWS:
                    with ui.HStack(height=20):
                        ui.Label(f"{name} [{unit}]", width=90)
                        self._labels[name] = [ui.Label("", width=75) for _ in self.COLS]

    def update(self, command, lin_vel_b, ang_vel_b):
        """command: (vx, vy, wz); lin_vel_b, ang_vel_b: base velocities of env 0 in the body frame."""
        command = [float(x) for x in command]
        actual = [float(x) for x in lin_vel_b] + [float(x) for x in ang_vel_b]
        cmd = [command[self._CMD_INDEX[n]] if n in self._CMD_INDEX else 0.0 for n, _ in self.ROWS]
        err = [a - c for a, c in zip(actual, cmd)]
        self._hist.append([abs(e) for e in err])
        avg = [sum(col) / len(self._hist) for col in zip(*self._hist)]
        for i, (name, _) in enumerate(self.ROWS):
            for label, value in zip(self._labels[name], (cmd[i], actual[i], err[i], avg[i])):
                label.text = f"{value:+.2f}"




import os
import pickle
from typing import Any

def reindex_feet(vec):
    return vec[:, [1, 0, 3, 2]]

def reindex(vec):
    return vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]

