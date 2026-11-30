# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""M20 Turn0H: Turn0 + 5-step policy observation history, nothing else (history ablation).

Compare with Turn0 (same commands, rewards and kernel) to see what history alone changes, and with Turn2
(history + 20 % turn-in-place + rough-ground stepping reward) to see what the other two changes add.

History is stacked per term, oldest first inside each term (see turn1_env_cfg.py); the critic is unchanged.
"""

from isaaclab.utils import configclass

from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg

POLICY_HISTORY_LENGTH = 5


@configclass
class DeeproboticsM20Turn0HEnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.observations.policy.history_length = POLICY_HISTORY_LENGTH
        self.observations.policy.flatten_history_dim = True

        if self.__class__.__name__ == "DeeproboticsM20Turn0HEnvCfg":
            self.disable_zero_weight_rewards()
