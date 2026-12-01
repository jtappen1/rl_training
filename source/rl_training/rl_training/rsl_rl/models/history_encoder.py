# Copyright (c) 2025 Deep Robotics

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RMA style history encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_nn_activation


class Conv1dEncoder(nn.Module):
    def __init__(
        self,
        history_shape: tuple[int, int], # (T, D) = (50, 57)
        channels: list[int],
        kernel_sizes: list[int],
        strides: list[int],
        hidden_sizes: list[int],
        output_size: int,
        projection_dim: int | None = 32,
        paddings: list[int] | None = None,
        nonlinearity: str = "elu",
        last_activation: str | None = None,
        latent_norm: bool = True,
    ):
        super().__init__()
        paddings = [0] * len(channels) if paddings is None else paddings
        if not len(channels) == len(kernel_sizes) == len(strides) == len(paddings):
            raise ValueError("Encoder channels, kernels, strides and paddings must have equal lengths.")

        time_steps, obs_dim = history_shape # (T, D)

        # if we want a linear projection in
        if projection_dim is not None:
            self.proj = nn.Sequential(nn.Linear(obs_dim, projection_dim), resolve_nn_activation(nonlinearity))
            conv_in = projection_dim
        else:
            self.proj = nn.Identity()
            conv_in = obs_dim

        layers: list[nn.Module] = []
        in_channels = [conv_in, *channels[:-1]]

        # Build the CNN layers
        for in_ch, out_ch, kernel, stride, padding in zip(in_channels, channels, kernel_sizes, strides, paddings):
            layers += [nn.Conv1d(in_ch, out_ch, kernel, stride, padding), resolve_nn_activation(nonlinearity)]

        self.conv = nn.Sequential(*layers)

        # Flattened size from a dummy pass (fails here if kernels/strides shrink T below 1).
        with torch.no_grad():
            conv_dim = self.conv(torch.zeros(1, conv_in, time_steps)).numel()

        # Set up MLP
        if hidden_sizes:
            self.head = MLP(conv_dim, output_size, hidden_sizes, nonlinearity, last_activation=last_activation)
        else:
            head = [nn.Linear(conv_dim, output_size)]
            if last_activation is not None:
                head.append(resolve_nn_activation(last_activation))
            self.head = nn.Sequential(*head)

        self.output_dim = output_size
        self.latent_norm = nn.LayerNorm(output_size) if latent_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                        # (B, T, D) -> (B, T, P)
        x = self.conv(x.transpose(1, 2))        # (B, P, T) -> (B, C, T')
        return self.latent_norm(self.head(x.flatten(start_dim=1))) # Flatten then out proj


class HistoryEncoderModel(MLPModel):
    """MLP actor whose input is the current obs plus a 1D-CNN latent of the obs history."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        selected_obs_group: str = "history",
        encoder_cfg: dict | None = None,
    ) -> None:
        if encoder_cfg is None or "output_size" not in encoder_cfg:
            raise ValueError("HistoryEncoderModel requires encoder_cfg.output_size.")
        if selected_obs_group not in obs_groups[obs_set]:
            raise ValueError(f"'{selected_obs_group}' not in obs_groups['{obs_set}'] = {obs_groups[obs_set]}")

        encoder = Conv1dEncoder(tuple(obs[selected_obs_group].shape[1:]), **encoder_cfg)
        self.output_latent_dim = encoder.output_dim
        self.selected_obs_group = selected_obs_group

        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        self.encoder = encoder

    def _get_latent_dim(self):
        return self.obs_dim + self.output_latent_dim

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = [g for g in obs_groups[obs_set] if g != self.selected_obs_group]
        return groups, sum(obs[g].shape[-1] for g in groups)

    def get_latent(self, obs, masks=None, hidden_state=None):
        # Build latent (normalizes and concats)
        latent_1d = super().get_latent(obs)
        z = self.encoder(obs[self.selected_obs_group])
        return torch.cat([latent_1d, z], dim=-1)
