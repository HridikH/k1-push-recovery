# Progress

Plain-language log of **new code** we've written and pushed, for standups, reports and slides.
Newest first. Each entry says what the code does, why, and what it means for the robot.
Concepts the code relies on are explained in the [Explainers](#explainers) at the bottom.

## Log

### Nov 12 · Push + DR task: `K1-Push-DR-Flat-v0`

**What it is:** the push task with wider physics randomization (03_domain_randomization.md), so
recovery has to work when the robot isn't exactly the simulated one. Every range contains HW3's:
existing ranges are only widened.

| Item | HW3 | DR |
|---|---|---|
| Foot friction | 0.75–1.25 | **0.4–1.25** |
| PD gains (kp, kd) | ×0.8–1.2 | **×0.7–1.3** |
| Trunk CoM shift | ±5 cm | **±7 cm** |
| Trunk payload | — | **×0.9–1.3 mass** (new `trunk_payload`) |
| Torque limits | — | **×0.8–1.0** (new `effort_limits`) |
| Command latency | 2–8 steps (10–40 ms) | **2–10 steps (10–50 ms)** |

**Push curriculum:** the push task's, **held at stage 1 (10–30 N·s)**. Training past stage 1
made the push-trained policy worse at every level, and stage1 is the policy we deploy, so the
DR run trains from HW3's `model_20999.pt` to the same point (3,001 fine-tune iterations,
iteration 24,000). Same PPO settings as stage1 (entropy 0.01), so DR is the only difference.

**Run:** `scripts/dr_chain.sh dr-s0 0 4096` (Delta; same chain as `push_chain.sh`). Then
`stage_checkpoints.py dr-s0 --prefix dr_s0 --experiment-dir logs/rsl_rl/k1_push_dr --max-stage 1`.

**Compare:** `eval_push_falls.py` with `--task K1-Push-Flat-v0` (HW3 physics) and again with
`--task K1-Push-DR-Flat-v0` (DR physics), for HW3, stage1 and dr_s0_stage1. Expect DR to cost a
little on HW3 physics and win on DR physics. The hardware push trials decide which one matters.

**How we know it's right:** `run.py check` proves DR = push task + these ranges + latency + the
stage-1 hold, and that every DR range contains HW3's. The config logic was tested on a mock K1
config. Not yet run on the real sim: start with `run.py check`, then watch the first job's log.

### Nov 2 · Readiness-based push ramp: `K1-Push-Adaptive-Flat-v0`

**Why:** the first push run (`K1-Push-Flat-v0`, Delta, 4,096 robots, fixed ramp) helped a lot
early and then undid it. One push per robot, 256 robots, falls within 2 s:

| Checkpoint | 5–20 N·s | 10–30 N·s | 15–40 N·s | 20–50 N·s |
|---|---|---|---|---|
| HW3 | 1% | 12% | 39% | 51% |
| stage0 (trained up to 5–20) | 0% | 3% | 16% | **32%** |
| stage1 (trained up to 10–30) | 0% | 3% | **13%** | 37% |
| stage2 (trained up to 15–40) | 1% | 11% | 30% | 47% |
| stage3 (trained up to 20–50) | 6% | 27% | 46% | 65% |

Training on survivable pushes **generalizes to harder ones** (stage1: 39% → 13% at 15–40 N·s,
pushes it never trained on). Training on 15–40 and 20–50 N·s made it worse at every level. In
W&B, `illegal_contact` stepped up at each stage switch and **never came down within a stage**;
`Policy/mean_std` rose from 0.41 to 0.63 (PPO not finding an improvement). Exploration was
not the problem. Most likely: at those levels too many training pushes can't be survived, so
they carry no learning signal and drown out the ones that could.

**What it is:** `K1-Push-Flat-v0` with two changes.
- **The push gets stronger only when it's survived.** A 13-step ladder from 5–20 to 20–50 N·s
  (the 4 test levels plus 3 steps between each). Every 200 iterations, with at least 3,000
  pushes counted, it steps up if ≥ 85% were survived and down if < 70% (tightened after the gentle-ramp run also degraded). A push is survived if
  there's no `fell_over`/`illegal_contact` within 2 s (same as the eval). The level is saved to
  `<run>.state.json`, so 4 h resumes carry on from it.
- **Fall penalty:** `is_terminated` reward, weight −400 (−8 per fall at 0.02 s steps), so
  falling costs about twice what it did.

**Starts from** `checkpoints/push_s0_stage1.pt`, the best fixed-ramp policy.

**Watching it (W&B):** `Curriculum/push_adaptive/level` (0–12; test levels at 0, 4, 8, 12),
`.../impulse_hi`, `.../survival`. Level climbing and staying = the robot is keeping up. Stuck
at one level for thousands of iterations = that's the limit for this setup.

**Where:** `k1_push/adaptive_cfgs.py` (task), `k1_push/mdp/adaptive.py` (survival counting +
curriculum), `scripts/adaptive_chain.sh` (Delta jobs, or `LOCAL=1` on a laptop),
`scripts/stage_checkpoints.py --state` (picks the 4 test-level checkpoints from the level
history). `run.py check` proves the task = push task + these changes only.

**How we know it's right:** survival counting and level decisions were tested on a mock
push/fall simulation with known fall rates (measured 95%/90%/70% survival vs 95/90/70 set;
climbed, held at 70%, resumed at the saved level after a restart, climbed again once survival
reached 84%). Not yet run on the real sim.

### Nov 1 · Push-trained policy config: `K1-Push-Flat-v0`

**What it is:** the baseline, plus **stick-like pushes on the trunk** that get stronger during
training.

**One push** = one force arrow on the trunk, held 0.05–0.15 s, then 3–6 s to recover before the
next. Each push draws a random **impulse** (how hard, in N·s), duration, direction, tilt (±20°)
and contact point (up to 12 cm up, ±7 cm sideways). The force is impulse ÷ duration, so a
short push is a sharp jab and a long one is a shove, with the same total effect. See
[What one push looks like](#what-one-push-looks-like).

**The ramp** (curriculum), counted in PPO iterations from the start of this run. The last column
is how often the HW3 policy falls from one push at that stage (256 robots):

| Stage | From iteration | Impulse | HW3 falls |
|---|---|---|---|
| 0 | 0 | 5–20 N·s | 0% |
| 1 | 1,000 | 10–30 N·s | 11% |
| 2 | 3,000 | 15–40 N·s | 33% |
| 3 | 6,000 | 20–50 N·s | 54% |

**How we picked them:** we pushed HW3 once each on 64 simulated robots, at fixed sizes, and
counted falls. It shrugs off anything under about 20 N·s (it already learned that from HW3's
training) and falls more and more above that. So the ramp starts at what HW3 can take and ends
where it falls about half the time: hard, but still possible to learn from.

**Two things we learned along the way (good for the report):**
- **Impulse (force × time) decides whether it falls, not force alone.** 300 N for 0.1 s and
  200 N for 0.15 s are both 30 N·s, and both knocked over about 40%. So the ramp picks the
  impulse directly. Our first version picked force and time separately, and most "big" pushes
  turned out to be small, because a big force usually came with a short time.
- **Bigger isn't always more useful.** 50 N·s on this 20 kg robot is a 2.5 m/s jolt. Much
  more than that can't be caught by stepping at all, so it would only teach the robot that
  falling is unavoidable.

**Also:** HW3's small velocity kicks stay, but come every 3–6 s instead of 1.5–4 s, so the
two kinds of push don't pile up. Everything else is the baseline, unchanged.

**The resume gotcha, fixed:** the ramp counts from the HW3 checkpoint's step count
(`PUSH_PARENT_STEP` = 504,024 for `model_20999.pt`, the policy on the robot), not from zero.
That keeps it right on the first job *and* on every 4 h restart. See
[The resume gotcha](#the-resume-gotcha). Tested: HW3 loads into the push task and the ramp
starts at stage 0.

**Watching it in viser:**
- Each push is a magenta arrow ending at a **yellow dot**, where it hits the trunk. The arrow's
  length is the impulse (2 cm per N·s, so 50 N·s = 1 m).
- Fallen robots reset instantly. Add `--no-terminations True` to keep them lying down.
- In the **Metrics** tab, tick the plots under "Select terms": `push_impulse` (N·s),
  `push_size` (N), `push_direction` (0° forward, 90° left, 180° back, 270° right),
  `push_height` and `push_side` (cm from the trunk's centre), and `push_stage` (0–3).
- `K1_PUSH_STAGE=<0-3>` before `run.py play` fixes the pushes at one stage. It only affects
  play, not training.
- The same numbers go to W&B under `Episode_Metrics/`. `push_impulse` is the biggest push per
  episode, which gives a "push strength over training" plot for free. The stage is
  `Curriculum/push_strength/stage`. It reaches 3 at about W&B iteration 27,000, because the
  fine-tune continues HW3's iteration count from about 21,000.

**Where:**
- `k1_push/mdp/events.py`: `trunk_impulse`, the push. It reuses mjlab's impulse timers and
  only changes how a push is picked and drawn.
- `k1_push/mdp/curriculums.py`: `event_param_curriculum`, the ramp. mjlab has ramps for
  rewards but not for pushes. W&B logs the current stage.
- `k1_push/mdp/metrics.py`: the push plots for viser and W&B.
- `k1_push/push_cfgs.py`: `push_env_cfg()`, which puts them together. It's registered in
  `k1_push/__init__.py`, logs to `no_fall_guys`, and is allowed in `run.py` and both Delta
  scripts.
- `scripts/checkpoint_step.py`: prints a checkpoint's step count, for the next parent.

**How we know it's right:**
- `run.py check`: the push task equals the baseline apart from the push changes, and the ramp
  only goes up.
- Smoke test: builds and steps; same inputs/outputs as HW3, so the HW3 checkpoint loads.
- New `tests/push_events.py`: runs the sim with frequent pushes and checks that every push's
  impulse, force and tilt are in range, the twist matches the contact point, every plot shows
  the real push, the ramp switches at the right iterations, and a reset clears any push.

**Next:** Delta smoke job (to measure iterations per hour), then submit the baseline and
push-trained runs, seed 0, both from HW3.

### Oct 28 · Baseline policy config: `K1-Velocity-Flat-v0`

**What it is:** the HW3 walker at **half speed**. That's the only change.

| | HW3 (final training speed) | Baseline (50%) |
|---|---|---|
| Forward | 1.75 m/s | 0.875 m/s |
| Backward | 1.5 m/s | 0.75 m/s |
| Sideways | 1.75 m/s | 0.875 m/s |
| Turning | 1.5 rad/s | 0.75 rad/s (≈ 43°/s) |

HW3 started fast and kept ramping its speed up during training. The baseline drops that ramp
and trains at the fixed half-speed range, in both training and the play viewer.

**What stays the same:** everything else, including HW3's **small velocity kicks** (a nudge of
up to 0.28 m/s every few seconds). They're standard in walking training, and the baseline
starts from HW3, which already learned with them. So the baseline is "the normal walker", and
push-trained adds real stick-style pushes on top.

**Safety:** push trials on the real robot still run at ≤ 0.4 m/s. That limit is set when we
deploy, not in training.

**Where:** `baseline_env_cfg()` in `k1_push/env_cfg.py`. It's registered as
`K1-Velocity-Flat-v0` in `k1_push/__init__.py`, logs to the `no_fall_guys` W&B project, and
is allowed in `run.py` and both Delta job scripts.

**How we know it's right:** `uv run python run.py check` now also proves the baseline equals
HW3 except for the speed, and that every speed limit is exactly half of HW3's. Changing the cap
by mistake makes the check fail (tested). The smoke test builds the env and steps it. Both
pass. The robot's inputs and outputs are the same size as HW3's, so the HW3 checkpoint loads
into it directly.

**Next:** train it on Delta, starting from the HW3 policy that's working on the robot.

---

## Explainers

### Velocity kick vs force impulse

Two ways to push a simulated robot:

- **Velocity kick:** the robot's speed is changed instantly, as if teleported a bit faster.
  It takes no time, ignores mass, and skips the ground and joints. Cheap and standard for
  training.
- **Force impulse:** a force pushes on a body part for a short time, like a real stick. Ground
  friction, joints, mass and tipping all happen naturally.

**Impulse** (N·s) = force × time. 100 N for 0.1 s = 10 N·s. For a velocity kick, the
equivalent is mass × speed change: 0.5 m/s on the 19.7 kg K1 ≈ 10 N·s.

**Our choice:** mostly force impulses on the trunk, because that's what a stick push is, plus
small velocity kicks for variety.

### What one push looks like

One push is **one force arrow**, held for 0.05–0.15 s, then off until the next push 3–6 s
later. The arrow is set by four random draws:

- **Impulse:** how hard (N·s, force × time). Grows during training (the curriculum).
- **Direction:** which way it points around the robot, seen from above. 0° = forward (shoved
  from behind), 90° = left, 180° = back, 270° = right.
- **Tilt:** how far it angles up or down from level, ±20°. Angled up makes the feet slip more
  (harder); angled down presses them into the ground (easier).
- **Contact point:** where on the trunk it lands. Higher makes the robot tip more; off-center
  makes it twist.

Direction splits the push between x and y. Tilt moves some of it into z. So a diagonal,
slightly downward push has x, y and z all nonzero at once.

### Why only the trunk

That's where the stick goes on the real robot (chest, back, sides, up to shoulder height).
Arm pushes partly get absorbed by the shoulder joint, head pushes aren't part of the hardware
tests, and leg hits are trips, which are a different skill. Trips are a stretch goal, via rough
terrain rather than foot pushes.

### Curriculum

Training starts with gentle pushes and makes them stronger in steps, like weights at the gym.
Starting at full strength, the robot just falls every time and learns nothing.

### The resume gotcha

A checkpoint saves the robot's weights **and** how many training steps have run. Fine-tuning
from HW3 starts the counter at HW3's total, which is huge. A curriculum written as "stronger at
step 1,000" would think it's long past that, and start at full strength. Fix: count steps from
the HW3 checkpoint's count. "Count from when this run started" sounds simpler, but Delta stops
jobs every 4 h and we restart from the last save; each restart would reset the ramp to gentle.
The parent's count is the same for every restart, so the ramp picks up where it left off.

## Nov 16: DR plateaued at 10-30 N·s; DR + adaptive ramp
- DR continued 24k -> ~26.4k: rewards and the training fall rate (~2-4%) flat the whole way.
  The DR policy survives almost every 10-30 N·s training push, so PPO has little left to learn
  there, and the fall test goes to 20-50 N·s, harder than DR ever trained on. Cancelled.
- New task K1-Push-DR-Adaptive-Flat-v0 = adaptive push ladder + exactly the DR task's physics
  randomization (`run.py check` verifies both). Starts from the latest DR checkpoint at ladder level 4
  (10-30 N·s), entropy 0.001, 4000 iterations: `PARENT=... scripts/dr_adaptive_chain.sh dra-s0 0 4096`.
- Goal: beat stage1 in the fall test on DR physics (eval --task K1-Push-DR-Flat-v0).
