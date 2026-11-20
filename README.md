# k1-push-recovery

Teaching a Booster K1 humanoid to get shoved and keep walking. PPO + push curriculum + domain
randomization in [mjlab](https://github.com/mujocolab/mjlab), trained on 4,096 parallel robots
on NCSA Delta GPUs.

CS 498 final project, Team 4: **Hridik Hingorani**, **Stuti Bhatia**, **Riddhi Chauhan**.
Originally developed in [Stuti-Bhatia/k1-push-recovery](https://github.com/Stuti-Bhatia/k1-push-recovery); this is the public copy.

## What's here

- **Stick-style pushes on the trunk** (`k1_push/mdp/events.py`): one force impulse with random
  direction, ±20° tilt and contact point. The curriculum ramps *impulse* (N·s), since impulse,
  not peak force, decides whether the robot falls.
- **Resume-safe push curriculum** (`k1_push/mdp/curriculums.py`): counts from the parent
  checkpoint's step, so Delta's 4-hour job restarts don't reset it.
- **Survival-gated adaptive ladder** (`k1_push/adaptive_cfgs.py`, `k1_push/mdp/adaptive.py`):
  13 levels from 5–20 to 20–50 N·s; steps up only at ≥ 85% survival.
- **Domain randomization** (`k1_push/dr_cfgs.py`): foot friction, PD gains, CoM shift, payload,
  torque limits and 10–50 ms command latency, each a superset of the baseline's ranges.
- **Config-diff checks** (`k1_push/check.py`): proves each task equals its parent except for
  the fields it owns.
- **Fall-rate benchmark** (`scripts/eval_push_falls.py`): 256 robots, one trunk push each,
  falls counted for 2 s, broken down by push strength and direction.

## Results so far (sim, 256 robots, % that fall from one push)

| Checkpoint | 5–20 N·s | 10–30 N·s | 15–40 N·s | 20–50 N·s |
|---|---|---|---|---|
| Baseline (no push training) | 1% | 12% | 39% | 51% |
| Push-trained, stage 1 (trained up to 10–30) | 0% | 3% | **13%** | 37% |

Training on survivable pushes generalizes to harder ones it never saw. Details and the
full table are in [PROGRESS.md](PROGRESS.md).

## Docs

- [PROGRESS.md](PROGRESS.md): plain-language log of what's done and why
- [TIMELINE.md](TIMELINE.md): schedule to the Dec 4 poster
- [architecture/](architecture/README.md): technical outline for each piece

## Withheld: the HW3 baseline walker

Every task starts from the CS 498 HW3 K1 walking policy. Its reward functions and weights are
graded coursework, so they are not published (`k1_push/hw3/` explains where they plug in).
Everything else in `k1_push/` is the project's own code.

Videos and write-up: [hridikhingorani.com](https://hridikhingorani.com)
