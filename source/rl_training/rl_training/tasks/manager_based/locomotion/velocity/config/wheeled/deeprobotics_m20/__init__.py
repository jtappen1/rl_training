# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause
# 
# # Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Flat-Deeprobotics-M20-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:DeeproboticsM20FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20FlatPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:DeeproboticsM20FlatTrainerCfg",
    },
)

gym.register(
    id="Rough-Deeprobotics-M20-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:DeeproboticsM20RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20RoughPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:DeeproboticsM20RoughTrainerCfg",
    },
)

# Domain randomization DR1 (docs/plans/M20_Domain_Randomization_DR1.md): vendor rough config + DR1 terms.
gym.register(
    id="Rough-Deeprobotics-M20-DR1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dr1_env_cfg:DeeproboticsM20DR1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20DR1PPORunnerCfg",
    },
)

# Cmd1: DR1 + command/reward changes for the real-robot issues (yaw-rate commands, lateral, standstill).
gym.register(
    id="Rough-Deeprobotics-M20-Cmd1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cmd1_env_cfg:DeeproboticsM20Cmd1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Cmd1PPORunnerCfg",
    },
)

# Turn0: Cmd1 without the scripted turn-in-place gait; wheel side-slip + energy penalties instead.
gym.register(
    id="Rough-Deeprobotics-M20-Turn0-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn0_env_cfg:DeeproboticsM20Turn0EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn0PPORunnerCfg",
    },
)

# Evaluation tasks (docs/plans/M20_Evaluation_Suite.md). scripts/eval/m20_eval.py builds its config from
# any M20 rough task instead; these ids are for running the eval config directly (e.g. with play.py).
gym.register(
    id="Eval-Deeprobotics-M20-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.eval_env_cfg:DeeproboticsM20EvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20RoughPPORunnerCfg",
    },
)

gym.register(
    id="Eval-Deeprobotics-M20-Randomized-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.eval_env_cfg:DeeproboticsM20EvalRandomizedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20RoughPPORunnerCfg",
    },
)

# Turn1: Turn0 with L1 (instead of L2) base roll/pitch-rate penalty.
gym.register(
    id="Rough-Deeprobotics-M20-Turn1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn1_env_cfg:DeeproboticsM20Turn1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn1PPORunnerCfg",
    },
)

# Turn1b: Turn1 with the L1 roll/pitch-rate penalty at the paper's weight (-0.4 instead of -1.2).
gym.register(
    id="Rough-Deeprobotics-M20-Turn1b-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn1b_env_cfg:DeeproboticsM20Turn1bEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn1bPPORunnerCfg",
    },
)

# Turn1bC: Turn1b with a re-balanced command mix (more turn in place, more heading in the general pool).
gym.register(
    id="Rough-Deeprobotics-M20-Turn1bC-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn1bc_env_cfg:DeeproboticsM20Turn1bCEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn1bCPPORunnerCfg",
    },
)

# Turn2: Turn0 with a load-aware wheel scrub penalty (replaces slip speed) and a light diagonal-lift hint
# when turning in place.
gym.register(
    id="Rough-Deeprobotics-M20-Turn2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn2_env_cfg:DeeproboticsM20Turn2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn2PPORunnerCfg",
    },
)

# Turn2T: Turn2 with a 4x stronger leg torque penalty (joint_torques_l2 -2.5e-5 -> -1e-4).
gym.register(
    id="Rough-Deeprobotics-M20-Turn2T-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn2t_env_cfg:DeeproboticsM20Turn2TEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn2TPPORunnerCfg",
    },
)

# Turn2T2: Turn2 with a 2x stronger leg torque penalty (joint_torques_l2 -2.5e-5 -> -5e-5), between Turn2 and Turn2T.
gym.register(
    id="Rough-Deeprobotics-M20-Turn2T2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn2t2_env_cfg:DeeproboticsM20Turn2T2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn2T2PPORunnerCfg",
    },
)

# Turn2TN: Turn2T without the diagonal-lift hint and with action_smooth_l2 -0.025 -> -0.0375.
gym.register(
    id="Rough-Deeprobotics-M20-Turn2TN-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn2tn_env_cfg:DeeproboticsM20Turn2TNEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn2TNPPORunnerCfg",
    },
)

# Turn2TS: Turn2T with a 1.5x stronger action-smoothness penalty (action_smooth_l2 -0.025 -> -0.0375).
gym.register(
    id="Rough-Deeprobotics-M20-Turn2TS-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.turn2ts_env_cfg:DeeproboticsM20Turn2TSEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsM20Turn2TSPPORunnerCfg",
    },
)
