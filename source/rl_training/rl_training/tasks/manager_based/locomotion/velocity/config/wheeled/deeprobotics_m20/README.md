# Active M20 configurations

| Config | Purpose |
| --- | --- |
| `rough_env_cfg.py`, `flat_env_cfg.py` | Stock baselines |
| `dr1_env_cfg.py` | Shared domain randomization |
| `cmd1_env_cfg.py` | Shared command distribution and tracking rewards |
| `turn0_env_cfg.py` | Turning baseline |
| `turn0lift_env_cfg.py` | Lift, hipx smoothing and relaxed turn posture |
| `turn0height_env_cfg.py` | Posture penalties replaced by body height and wheel footprint; stronger lift |
| `eval_env_cfg.py` | Nominal and randomized evaluation environments |

Inheritance: stock rough → DR1 → Cmd1 → Turn0 → Turn0Lift → Turn0Height.

Relevant prior results are summarized in `docs/m20_turning_findings.md`.
Current settings and validation instructions are in `docs/plans/M20_Turn0Lift.md`.
