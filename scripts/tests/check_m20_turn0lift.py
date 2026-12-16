"""Isaac Sim smoke and behavioral checks for Turn0Lift (no training).

Run with the env_isaaclab Python interpreter from the repository root.
"""
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import torch
import gymnasium as gym
import rl_training.tasks
from isaaclab_tasks.utils import parse_env_cfg
from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards
from rl_training.tasks.manager_based.locomotion.velocity.mdp.turn_lift import JointActionSecondDifference, terrain_diagonal_lift, hipx_posture_relaxed_turn
from types import SimpleNamespace as NS

cfg = parse_env_cfg('Rough-Deeprobotics-M20-Turn0Lift-v0', device='cuda:0', num_envs=4)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import DeeproboticsM20Turn0LiftPPORunnerCfg, DeeproboticsM20Turn0PPORunnerCfg
assert DeeproboticsM20Turn0LiftPPORunnerCfg().algorithm.entropy_coef == 0.006
assert DeeproboticsM20Turn0LiftPPORunnerCfg().max_iterations == 3000
assert DeeproboticsM20Turn0PPORunnerCfg().algorithm.entropy_coef == 0.003
assert cfg.rewards.hipx_torques_l2.weight == -2e-4
assert cfg.rewards.action_rate_l2.weight == -0.01
assert cfg.rewards.action_smooth_l2.weight == -0.025
assert cfg.rewards.hipx_joint_pos_penalty.params['turn_scale'] == 2/3
assert cfg.rewards.hipy_joint_pos_penalty.params['ang_cmd_threshold'] == 0.1
assert cfg.rewards.knee_joint_pos_penalty.params['ang_cmd_threshold'] == 0.1
assert cfg.rewards.turn_terrain_lift.params['target_height'] == .025
cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.scene.terrain.terrain_generator.num_cols = 2
cfg.scene.terrain.max_init_terrain_level = 1

env = gym.make('Rough-Deeprobotics-M20-Turn0Lift-v0', cfg=cfg).unwrapped
obs, _ = env.reset()
rewards.gait_level = 1.0
for i in range(12):
    obs, reward, terminated, truncated, info = env.step(torch.zeros(4, env.action_manager.total_action_dim, device=env.device))
    assert torch.isfinite(reward).all()
    for wheel in ['fl', 'hr', 'fr', 'hl']:
        hits = env.scene.sensors[f'turn_ground_{wheel}_wheel'].data.ray_hits_w
        assert hits.shape == (4, 1, 3), hits.shape
        assert torch.isfinite(hits).all(), hits
    if i == 5:
        env._reset_idx(torch.tensor([0], device=env.device))
print('PASS: registered config, 12 simulation steps, per-wheel ground rays, partial reset, finite rewards', flush=True)

# Exercise reward behavior with controlled states, independent of learned motion.
rewards.gait_level = 1.0
params = cfg.rewards.action_smooth_l2_hipx.params
term = JointActionSecondDifference(cfg.rewards.action_smooth_l2_hipx, env)
actions = env.action_manager.action
old_actions = actions.clone()
for v in [0., 1., 2.]:
    actions.zero_(); actions[:, term.indices] = v
    out = term(env, **params)
    assert torch.equal(out, torch.zeros_like(out))
actions.zero_()
out = term(env, **params)
assert torch.allclose(out, torch.full_like(out, 36.)), out
term.reset([0])
out = term(env, **params)
assert out[0] == 0 and (out[1:] > 0).all()
actions.copy_(old_actions)
print('PASS: linear action ramps, reversal through zero, per-env reset isolation', flush=True)

class Scene(dict):
    @property
    def sensors(self): return self
robot = NS(data=NS(body_pos_w=torch.zeros(4,4,3), body_quat_w=torch.zeros(4,4,4)))
robot.data.body_quat_w[...,0] = 1
robot.data.body_pos_w[...,2] = .09
robot.data.body_pos_w[:,:2,2] += .025
contact = NS(data=NS(current_contact_time=torch.tensor([[0.,0.,1.,1.]]).repeat(4,1), current_air_time=torch.tensor([[.1,.1,0.,0.]]).repeat(4,1)))
scene=Scene(robot=robot, contact_forces=contact)
for i in range(4): scene[f'ray{i}']=NS(data=NS(ray_hits_w=torch.zeros(4,1,3)))
cmd=torch.tensor([[0.,0.,.5],[0.,0.,-.5],[1.,0.,0.],[0.,0.,0.]])
fake=NS(scene=scene,num_envs=4,device='cpu',command_manager=NS(get_command=lambda _:cmd))
p=dict(command_name='base_velocity',asset_cfg=NS(name='robot',body_ids=[0,1,2,3]),sensor_cfg=NS(name='contact_forces',body_ids=[0,1,2,3]),height_sensor_names=[f'ray{i}' for i in range(4)])
assert torch.allclose(terrain_diagonal_lift(fake,**p),torch.tensor([1.,1.,0.,0.]),atol=1e-5)
# Bumps are not clearance: lift terrain beneath the pair by the same amount.
for i in range(2): scene[f'ray{i}'].data.ray_hits_w[...,2] = .025
assert terrain_diagonal_lift(fake,**p).abs().max() < 1e-5
for i in range(2): scene[f'ray{i}'].data.ray_hits_w[...,2] = 0
contact.data.current_air_time[:,:2] = .4
assert terrain_diagonal_lift(fake,**p).abs().max() == 0
contact.data.current_air_time[:,:2] = .1
scene['ray0'].data.ray_hits_w[...,2] = float('inf')
assert torch.isfinite(terrain_diagonal_lift(fake,**p)).all()
assert terrain_diagonal_lift(fake,**p).abs().max() == 0
# Check posture scaling retains standing, straight driving and lateral exemption.
robot.data.joint_pos = torch.ones(4, 4)
robot.data.default_joint_pos = torch.zeros(4, 4)
robot.data.root_lin_vel_b = torch.zeros(4, 3)
cmd[:] = torch.tensor([[0., 0., .5], [1., 0., 0.], [0., 0., 0.], [0., .5, 0.]])
posture = hipx_posture_relaxed_turn(
    fake, 'base_velocity', NS(name='robot', joint_ids=[0,1,2,3]),
    stand_still_scale=2., velocity_threshold=.1, command_threshold=.1,
)
assert torch.allclose(posture, torch.tensor([4/3, 2., 4., 0.])), posture
print('PASS: both turn directions, straight/standing gates, terrain-relative height, long airtime, missing rays, posture scaling', flush=True)
env.close()
app.close()
