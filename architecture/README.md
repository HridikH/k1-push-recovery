# Architecture

> **Status:** 01 baseline and 02 push training are implemented; 03–07 are drafts. Each doc
> ends with its open questions; resolve them before implementing that piece.

How the three policies from the proposal get built, trained, benchmarked and deployed. Dates
are in [TIMELINE.md](../TIMELINE.md).

| Doc | Covers | Needed by |
|---|---|---|
| [01_baseline.md](01_baseline.md) | Baseline config: HW3 at 50% speed (implemented) | Oct 30 submit |
| [02_push_training.md](02_push_training.md) | Trunk impulses + velocity kicks, push curriculum | Oct 30 submit |
| [03_domain_randomization.md](03_domain_randomization.md) | Mass, friction, motor strength, latency | Nov 4 submit |
| [04_push_benchmark.md](04_push_benchmark.md) | Minimal sim sweep (low priority) | Nov 5 midpoint |
| [05_capture_point.md](05_capture_point.md) | Capture-point reward ablation | Nov 9 submit |
| [06_deployment_and_hardware.md](06_deployment_and_hardware.md) | Export, robot deploy, push protocol, trial logging | Oct 28 (rehearsal) |
| [07_delta_training_ops.md](07_delta_training_ops.md) | sbatch, fine-tuning, resumes, seeds, W&B | Oct 29 smoke job |

## The three policies

```
HW3 checkpoint (Course-Booster-K1-Rewards)
   │
   ├─► K1-Velocity-Flat-v0   baseline       = HW3 config − speed curriculum, commands at 50% of HW3's top speed
   │
   └─► K1-Push-Flat-v0       push-trained   = baseline + trunk impulses (ramped) + velocity kicks
          │
          └─► K1-Push-DR-Flat-v0  push + DR = push-trained + wider/added randomization

   (optional) K1-Push-CP-Flat-v0  capture-point ablation = push-trained + capture-point reward
```

Arrows are "fine-tunes from". Push-trained starts from HW3 rather than from the baseline. That
is open decision **D1** in the timeline, and it's what lets push-trained finish by the midpoint.

## Code layout

```
k1_push/
  __init__.py        # register_mjlab_task(...) for each task ID
  env_cfg.py         # course_env_cfg() (HW3, unchanged) + baseline_env_cfg()
  push_cfgs.py       # push_env_cfg(), push_dr_env_cfg(), push_cp_env_cfg()
  rewards.py         # HW3 rewards (+ capture_point term)
  mdp/
    curriculums.py   # event_param_curriculum (mjlab has none for events)
    events.py        # trunk_impulse: apply_body_impulse sampled as size, direction, tilt, contact point
  check.py           # login-node parity checks, extended per task
scripts/
  checkpoint_step.py # prints a checkpoint's common_step_counter (for PUSH_PARENT_STEP)
  eval_push_sweep.py # 04
  export_policy.py   # 06
hardware/
  README.md          # push protocol
  trials.csv         # one row per push trial
```

## Rules every piece follows

- **Factory chaining, not copy-paste.** Each `*_env_cfg(play)` calls the previous factory and
  edits the result. A piece that edits something it doesn't own is a bug.
- **`check.py` asserts the diff.** For each new task, everything except the fields that task
  owns must equal the previous task's config. This is how we prove "only pushes changed".
- **`booster_mjlab` is upstream and read-only.** Override fields from `k1_push/`.
- **Importable without a GPU**, so configs can be checked on the login node.
- **Play configs inherit the same caps.** The upstream flat play config raises commands to
  2.5 m/s; every task here overrides that back to the baseline cap.
