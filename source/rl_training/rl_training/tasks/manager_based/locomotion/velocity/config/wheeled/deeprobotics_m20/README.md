# M20 configurations

| Config | Purpose |
| --- | --- |
| `rough_env_cfg.py`, `flat_env_cfg.py` | Stock baselines |
| `dr1_env_cfg.py` | Shared domain randomization |
| `cmd1_env_cfg.py` | Shared command distribution and tracking rewards |
| `turn0_env_cfg.py` | Turning baseline |
| `turn0lift_env_cfg.py` | Lift, hipx smoothing and relaxed turn posture |
| `turn0height_env_cfg.py` | Body height and wheel footprint instead of posture penalties. **Run 7**: best on the robot |
| `smooth0_env_cfg.py` | Run 7 retuned for skid-steer turning and smoother actions (current work) |
| `symmetry.py` | Left/right mirroring of training data (Turn0Height, Smooth0) |
| `eval_env_cfg.py` | Nominal and randomized evaluation environments |

Inheritance: stock rough → DR1 → Cmd1 → Turn0 → Turn0Lift → Turn0Height → Smooth0.
Each config's docstring lists what it changes and why.

## Train → evaluate → tune

Run from the repo root in the `env_isaaclab` environment.

**1. Train** (3000 iterations; logs go to `logs/rsl_rl/<experiment>/<date>_<run_name>/`):

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task=Rough-Deeprobotics-M20-Smooth0-v0 \
    --headless --num_envs=8192 --max_iterations=3000 --run_name smooth0_r6
```

**2. Evaluate** at iterations 1000 and 2000, and at the end:

```bash
python scripts/eval/m20_eval_suite.py --checkpoints <run>/model_2000.pt --passes randomized
python scripts/eval/m20_turn_lift_diag.py --checkpoint <run>/model_2000.pt \
    --agent_task Rough-Deeprobotics-M20-Smooth0-v0 --headless
```

Compare against Turn0 (`model_4999`) and Turn0Height run 7 (`model_2999`) with `scripts/eval/m20_compare.py`.
Count a change of about 10 % as real. Smaller gaps are run-to-run noise.

**3. Tune**: if a run is clearly worse at 1000 or 2000, stop it, change one weight and restart.
- Change one thing per run, by at most 2–3x.
- Tune existing rewards; don't add new ones.
- Confirm the change with `python scripts/tools/compare_runs.py <old run> <new run>`. It diffs the saved `params/env.yaml`.
- Train a run that does well to 5000 iterations.

**4. Export** for the robot:

```bash
python scripts/tools/export_onnx_fast.py --checkpoint_path <run>/model_2999.pt --robot m20 \
    --output_path <run>/exported/<name>.onnx
```

The export script writes an old default pose (hip-y/knee -0.6/1.0) into the ONNX metadata. Training uses -0.3/0.6.
Fix `default_joint_pos` in the exported file, or pass `--no_metadata`.

## Results so far

- **Turn0Height run 7**: matched left/right turns, less scraping, narrower stance going downhill. Best on the robot.
  Weak on the stairs-descent test and rocks on abrupt command changes.
- **Smooth0**: run 4 is the best finished run. Turning is as good as run 7 (yaw error 0.147 vs 0.157, rough turns
  99.8 %) and actions on straight driving change 29 % less. Run 5 adds higher torque penalties.

Older results: `docs/m20_turning_findings.md`. Turn0Lift settings and validation: `docs/plans/M20_Turn0Lift.md`.
