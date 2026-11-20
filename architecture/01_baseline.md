# 01 · Baseline: `K1-Velocity-Flat-v0`

> **Status: implemented** (`k1_push/env_cfg.py`), not yet trained.

**Goal:** the HW3 walker at half speed. Everything else in the comparison is measured against
it.

## What differs from HW3

| HW3 behavior (from `velocity_env_cfg.py` / `env_cfgs.py`) | Baseline |
|---|---|
| `command_vel` curriculum ramps commands up to x (−1.5, 1.75), y ±1.75, yaw ±1.5 | **Removed**, so the speed can't ramp |
| Command ranges up to that final stage (train), ±2.5 m/s (flat play) | **Fixed at 50% of HW3's final stage**, train and play (D5) |
| `push_robot`: velocity kick every 1.5–4 s, ±0.28 m/s in x/y | **Kept.** Standard small pushes; the baseline fine-tunes from a policy that learned with them anyway |
| Reset kicks the base with up to ±1 m/s in x/y | Kept |
| Startup randomization: friction, encoder bias, PD gains, trunk/limb inertia, ground contact | Kept (D4) |
| Actuator command delay, 2–8 physics steps (10–40 ms) | Kept |

The cap, in `COMMAND_CAP`:

| | HW3 final | Baseline (50%) |
|---|---|---|
| Forward | 1.75 m/s | 0.875 m/s |
| Backward | 1.5 m/s | 0.75 m/s |
| Sideways | ±1.75 m/s | ±0.875 m/s |
| Turning | ±1.5 rad/s | ±0.75 rad/s |

**Hardware safety is enforced at deployment, not here.** Push trials run at 0.2–0.4 m/s, with
the command range capped in the deploy config ([06](06_deployment_and_hardware.md)).

In the report, describe the baseline as "the standard HW3 walker, including its default small
pushes", not "no push training".

## Implementation

```python
COMMAND_SPEED_FRACTION = 0.5
COMMAND_CAP = dict(lin_vel_x=(-0.75, 0.875), lin_vel_y=(-0.875, 0.875), ang_vel_z=(-0.75, 0.75))

def baseline_env_cfg(play=False):
    cfg = course_env_cfg(play=play)          # HW3 rewards, unchanged
    cfg.curriculum.pop("command_vel")
    for name, value in COMMAND_CAP.items():
        setattr(cfg.commands["twist"].ranges, name, value)   # train and play
    return cfg
```

- Registered in `k1_push/__init__.py` with HW3's PPO config and `BoosterOnPolicyRunner`,
  `experiment_name = "k1_velocity_baseline"`, W&B project `no_fall_guys`.
- Listed in `run.py` `SUPPORTED_TASKS` and both sbatch scripts' task lists.

## Checks (`check.py`, passing)

- `push_robot` is still there; `command_vel` is gone.
- Every cap equals `COMMAND_SPEED_FRACTION` × HW3's final curriculum stage, in train and play.
- Everything else equals `Course-Booster-K1-Rewards`; the PPO settings and runner are HW3's.
- `tests/smoke_env.py --task K1-Velocity-Flat-v0` passes on CPU. Sizes match HW3 (actor 75,
  critic 90, actions 22), so the HW3 checkpoint loads directly.

## Training

Fine-tune from the HW3 checkpoint deployed on the robot ([07](07_delta_training_ops.md)). The
policy only has to settle into a narrower speed range, so it should converge fast. Judge it by
tracking error at 0.2, 0.4 and 0.8 m/s, and by a viser look.
