# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

from isaaclab.utils import configclass

import copy
from .turn0_env_cfg import DeeproboticsM20Turn0EnvCfg


@configclass
class DeeproboticsM20History0EnvCfg(DeeproboticsM20Turn0EnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.observations.history = copy.deepcopy(self.observations.policy)
        self.observations.history.history_length = 50
        self.observations.history.flatten_history_dim = False

        if self.__class__.__name__ == "DeeproboticsM20History0EnvCfg":
            self.disable_zero_weight_rewards()
