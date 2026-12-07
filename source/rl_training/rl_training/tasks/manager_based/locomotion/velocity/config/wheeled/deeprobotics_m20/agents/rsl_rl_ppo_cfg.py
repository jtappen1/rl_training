# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class DeeproboticsM20RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 500
    experiment_name = "deeprobotics_m20_rough"
    # W&B by default (run `wandb login` once; `--logger tensorboard` still works per run).
    # TensorBoard event files are written to the run directory either way.
    logger = "wandb"
    wandb_project = "deeprobotics_m20"
    empirical_normalization = False
    clip_actions = 100
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DeeproboticsM20FlatPPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "deeprobotics_m20_flat"


@configclass
class DeeproboticsM20DR1PPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    """Vendor PPO settings unchanged; separate log directory for DR1 runs."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_dr1"


@configclass
class DeeproboticsM20Cmd1PPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    """Vendor PPO settings unchanged; separate log directory for Cmd1 runs."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_cmd1"


@configclass
class DeeproboticsM20Turn0PPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    """Vendor PPO settings unchanged; separate log directory for Turn0 runs."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn0"


@configclass
class DeeproboticsM20Turn1PPORunnerCfg(DeeproboticsM20Turn0PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn1"


@configclass
class DeeproboticsM20Turn1bPPORunnerCfg(DeeproboticsM20Turn1PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn1b"


@configclass
class DeeproboticsM20Turn1bCPPORunnerCfg(DeeproboticsM20Turn1bPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn1bc"


@configclass
class DeeproboticsM20Turn2PPORunnerCfg(DeeproboticsM20Turn0PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn2"


@configclass
class DeeproboticsM20Turn2TPPORunnerCfg(DeeproboticsM20Turn2PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn2t"


@configclass
class DeeproboticsM20Turn2T2PPORunnerCfg(DeeproboticsM20Turn2PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn2t2"


@configclass
class DeeproboticsM20Turn2TNPPORunnerCfg(DeeproboticsM20Turn2TPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn2tn"


@configclass
class DeeproboticsM20Turn2TSPPORunnerCfg(DeeproboticsM20Turn2TPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn2ts"
