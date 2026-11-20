# Timeline

> **Status: draft, pending team approval.** Items marked **(D#)** are open decisions, listed at
> the bottom.

Planning assumption: **one Delta training run takes 5 days** from `sbatch` to a usable
checkpoint (queue waits + 4 h wall-time resumes). Runs that don't depend on each other are
submitted at the same time.

We're about two weeks behind the proposal's original plan, which had the baseline, push
curriculum and sim push test done by Oct 27. The schedule below keeps the proposal's fixed
dates: midpoint Nov 5, capture-point ablation Nov 18–20, fall break Nov 21–29, final benchmark
Nov 30–Dec 3, poster Dec 4.

## Schedule

| Date | Code / Delta | Hardware / deployment |
|---|---|---|
| **Wed Oct 28 – Thu Oct 29** | Delta smoke job on the HW3 task ([07](architecture/07_delta_training_ops.md)). Write baseline + push configs and push curriculum ([01](architecture/01_baseline.md), [02](architecture/02_push_training.md)). | **Deploy 0: HW3 policy**, as a pipeline rehearsal: export, check obs/action ordering, walk on gantry ([06](architecture/06_deployment_and_hardware.md)). |
| **Fri Oct 30** | **Submit** baseline + push-trained, seed 0, both from the HW3 checkpoint **(D1)**. ETA Nov 4. | Write the push protocol; test trial logging on HW3. |
| Sat Oct 31 – Tue Nov 3 | Write DR config ([03](architecture/03_domain_randomization.md)), minimal push sweep ([04](architecture/04_push_benchmark.md), low priority), deploy export script. | Practice runs on HW3. |
| **Wed Nov 4** | Baseline + push-trained finish. **Submit** DR seed 0 (from push ckpt), and baseline + push-trained seeds 1, 2. ETA Nov 9. | **Deploy 1: baseline.** Calibrate light/medium/hard stick levels, then lock them. |
| **Thu Nov 5 (midpoint)** | Sim sweep: baseline vs push-trained. | Hardware walking demo; first push trials on the baseline. |
| Fri Nov 6 – Sun Nov 8 | Write capture-point reward term ([05](architecture/05_capture_point.md)). | **Deploy 2: push-trained.** Push trials. |
| **Mon Nov 9** | DR seed 0 + seeds 1, 2 of baseline/push finish. **Submit** DR seeds 1, 2 and capture-point seed 0. ETA Nov 14. | |
| Tue Nov 10 – Fri Nov 13 | Sim sweep, all three policies (seed 0). | Push-trained trials continue. |
| **Sat Nov 14** | All seeds + capture-point finish. **Freeze final checkpoints.** | **Deploy 3: push + DR** (Nov 14–17). Push trials. |
| Wed Nov 18 – Fri Nov 20 | Capture-point ablation analysis. | **Deploy 4 (optional): capture-point** if sim shows a gain. |
| Sat Nov 21 – Sun Nov 29 (fall break) | Sweeps across all seeds; plots. **Last retrain must be submitted by Tue Nov 24.** Stretch, only if ahead: get-up policy, or rough-terrain fine-tune for trip robustness ([02](architecture/02_push_training.md#stretch-trip-robustness)). | No hardware. |
| Mon Nov 30 – Thu Dec 3 | — | **Final 108-trial benchmark** on frozen checkpoints. |
| **Fri Dec 4** | Poster: hardware demo, sim-to-real results, report, code. | |

## Deployments at a glance

| # | Policy | Window | Purpose |
|---|---|---|---|
| 0 | HW3 (existing) | Oct 28–Nov 3 | Rehearse export → robot → logging before any new policy exists |
| 1 | Baseline | Nov 4–5 | Walking demo; calibrate and lock push levels |
| 2 | Push-trained | Nov 6–13 | First push-recovery trials |
| 3 | Push + DR | Nov 14–17 | DR trials |
| 4 | Capture-point (optional) | Nov 18–20 | Ablation on hardware |
| Final | All three, frozen | Nov 30–Dec 3 | 108-trial benchmark |

## Risks

- **No slack before the midpoint.** A run that has to be redone costs 5 days. Everything
  submitted Oct 30 passes `run.py check`, a smoke run and a viser look first.
- **Concurrent job limits.** Nov 4 and Nov 9 each submit 3 jobs at once. If per-user Slurm
  limits block that, split jobs across our three accounts. Otherwise seeds 1–2 slip by 5 days,
  into fall break, which is still OK.
- **Wall-time resumes.** Jobs are capped at 4 h, so each run needs resubmitting until it
  finishes. Assign an owner per run.
- **Fall break cutoff.** Nothing trained after Nov 24 can reach the final hardware benchmark.

## Open decisions

- **D1. Decided: yes.** Start baseline and push-trained in parallel from HW3. This breaks the "each policy
  starts from the previous one's checkpoint" rule for push-trained. Without it, push-trained
  finishes Nov 9 and misses the midpoint. Recommended: yes.
- **D2. Decided:** train with trunk force impulses (main, ramped) plus HW3's velocity kicks
  (secondary). The benchmark is low priority ([02](architecture/02_push_training.md)).
- **D3. Decided: the proposal.** Which plan the team follows: the proposal (baseline / push / push+DR) or the task
  board (Run 0 = HW3 + pushes, Runs 1–2 = reward variants). Recommended: the proposal.
- **D4. Decided: yes.** HW3 randomization stays in the baseline. Recommended: yes, so the baseline transfers to
  the robot ([01](architecture/01_baseline.md)).
- **D5. Decided.** Training commands at 50% of HW3's final speeds: x (−0.75, 0.875) m/s,
  y ±0.875 m/s, yaw ±0.75 rad/s. HW3's velocity kicks stay in the baseline. Push trials run at
  ≤ 0.4 m/s, capped at deployment.
- **D6. Decided.** Hardware trials use seed 0; all seeds are evaluated in sim.
