# 07 · Delta training operations

> **Status: draft, pending approval.**

**Goal:** get runs submitted on time and finished, given about 5 days per run and a 4 h wall-time
cap per job.

## Submitting

```bash
sbatch scripts/train_delta.sbatch <Task-Id> --env.scene.num-envs 4096 \
    --agent.seed <k> --agent.run-name <task>-seed<k> --agent.wandb-project no_fall_guys \
    --agent.resume True --wandb-run-path <org>/no_fall_guys/<parent-run-id>   # fine-tune parent
```

- New task IDs have to be added to the sbatch `case` list so they get `uv run --locked --no-dev`.
- **W&B project:** `no_fall_guys`.
- Every run logs its task ID, seed and **parent checkpoint** in the W&B config (`CLAUDE.md`
  convention).

## Fine-tuning from a parent checkpoint

- `--agent.resume True` plus `--wandb-run-path` (and optionally `--wandb-checkpoint-name`)
  loads weights from another run. Without `--agent.resume True`, the W&B path is ignored.
  This works across task IDs. Resuming with `load_run` doesn't, because `load_run` only searches
  the current task's experiment folder.
- What carries over: policy weights, obs normalization stats, optimizer state, **iteration
  number and `common_step_counter`**. The step counter matters for the push curriculum (see the
  resume gotcha in [02](02_push_training.md)).
- Verify on the smoke job: load the HW3 checkpoint into the baseline task and confirm the
  shapes match (actor 75, critic 90, actions 22) and the iteration count it resumes from.
  The baseline's sizes are already confirmed by `tests/smoke_env.py`.

### Parent checkpoint from a local file (HW3 is in a personal W&B account)

**HW3 parent (the policy on the robot):** `model_20999.pt` from Hridik's
`logs/rsl_rl/course_k1_rewards/2026-10-07_01-16-45_resumed/` on Delta (task
`Course-Booster-K1-Rewards`, W&B run `uvgjpdb5` in his personal `mjlab` project). Its ONNX is
the one deployed.

`load_run` only searches `<log-root>/<this task's experiment_name>/`, so copy the parent run
folder there:

```bash
# on Delta, from the repo root
mkdir -p logs/rsl_rl/k1_velocity_baseline/hw3_parent
cp <path>/model_20999.pt logs/rsl_rl/k1_velocity_baseline/hw3_parent/
sbatch scripts/train_delta.sbatch K1-Velocity-Flat-v0 --env.scene.num-envs 4096 \
    --agent.seed 0 --agent.run-name K1-Velocity-Flat-v0-seed0 \
    --agent.resume True --agent.load-run hw3_parent --agent.load-checkpoint model_20999.pt
```

The same goes for the push task, using its own experiment folder (`k1_push_flat`).
`PUSH_PARENT_STEP` in `k1_push/push_cfgs.py` must equal the parent's counter, so the push
curriculum starts from stage 0. For HW3's `model_20999.pt` it's 504024, already set. For a new
parent, read it with `uv run python scripts/checkpoint_step.py <path>/model_<N>.pt`.

The checkpoint is also committed on the `recovery_rewards` branch, so on Delta:
`git show origin/recovery_rewards:checkpoints/model_20999.pt > logs/rsl_rl/<experiment>/hw3_parent/model_20999.pt`.

## Wall-time resumes

- Each job is capped at 4 h. A run is a chain of jobs, each resuming from the last checkpoint
  of the previous one (`save_interval = 50` iterations).
- `max_iterations` is 30,000 in the HW3 PPO config, far more than a fine-tune needs. Set it per
  task from the smoke job's iterations-per-hour, aiming for ≤ 3 jobs per run.
- Optional helper: `scripts/resubmit.sh <run>` submits the next job with `--dependency=afterany`
  on the current one, so the chain continues without someone at a terminal.

## Seeds and the job calendar

| Submit | Jobs | Parent |
|---|---|---|
| Oct 30 | baseline s0, push s0 | HW3 |
| Nov 4 | DR s0; baseline s1, s2; push s1, s2 | push s0; HW3 |
| Nov 9 | DR s1, s2; capture-point s0 | push s1, s2; push s0 |
| ≤ Nov 24 | any retrain | — |

Peak load is 5 jobs at once on Nov 4. Check the per-user Slurm limit (`sacctmgr show assoc
user=$USER`) during the smoke job. If it's low, spread jobs across our three accounts.

## Budget check

The proposal estimated 2–4 GPU-hours per run and 150 GPU-hours total. With 4 h jobs and up to
3 jobs per run, that's ≤ 12 GPU-hours per run. 10 planned runs plus sweeps comes to about
130 GPU-hours, within budget if nothing has to be redone more than once. Track actual hours
after the first runs.

## Smoke job (Oct 29) must confirm

1. The sbatch repo check passes and `logs/slurm-<id>.out` is written.
2. W&B receives the run.
3. Iterations per hour at 4096 envs on A100 / A40.
4. Loading the HW3 checkpoint into a new task works (shapes, iteration count).
5. The per-user concurrent job limit.
