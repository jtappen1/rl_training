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
class DeeproboticsM20History0PPORunnerCfg(DeeproboticsM20Turn0PPORunnerCfg):
    """Turn0 + 1D-CNN history encoder (50 frames -> 16-dim latent) on the actor."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_history0"
        self.obs_groups = {"actor": ["policy", "history"], "critic": ["critic"]}
        self.actor = dict(
            class_name="rl_training.rsl_rl.models.history_encoder:HistoryEncoderModel",
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0, std_type="log"),
            selected_obs_group="history",
            encoder_cfg=dict(
                channels=[32, 32, 32],
                kernel_sizes=[8, 5, 5],
                strides=[4, 1, 1],
                hidden_sizes=[],
                output_size=16,
                projection_dim=32,
                nonlinearity="elu",
                latent_norm=False,  # History0 was trained without the LayerNorm on z; keeps its checkpoints loadable
            ),
        )
        # plain dict: this repo's train.py passes actor/critic dicts through as-is, and RslRlMLPModelCfg
        # would serialize its legacy fields (stochastic, init_noise_std, ...) which MLPModel rejects
        self.critic = dict(class_name="MLPModel", hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)


@configclass
class DeeproboticsM20History1PPORunnerCfg(DeeproboticsM20History0PPORunnerCfg):
    """History0 + LayerNorm on the 16-dim latent.

    History0's adaptive LR ran ~40% below Turn0's (289 iterations at the 1e-5 floor vs 8): encoder updates shifted the
    unbounded latent and spiked the policy KL. LayerNorm keeps z at a fixed scale.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_m20_history1"
        self.actor["encoder_cfg"]["latent_norm"] = True
