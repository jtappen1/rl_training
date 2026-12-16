# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from ..symmetry import compute_symmetric_states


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
class DeeproboticsM20Turn0LiftPPORunnerCfg(DeeproboticsM20Turn0PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn0lift"
        self.max_iterations = 3000
        self.algorithm.entropy_coef = 0.006


@configclass
class DeeproboticsM20Turn0HeightPPORunnerCfg(DeeproboticsM20Turn0LiftPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_turn0height"
        # Run 7: train on every batch twice, as recorded and mirrored left/right, so left and right turns match.
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, use_mirror_loss=False, data_augmentation_func=compute_symmetric_states
        )


@configclass
class DeeproboticsM20Smooth0PPORunnerCfg(DeeproboticsM20Turn0HeightPPORunnerCfg):
    """Turn0Height settings (3000 iterations, entropy 0.006, mirrored data); separate log directory."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_smooth0"

