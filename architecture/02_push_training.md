# 02 · Push training: `K1-Push-Flat-v0`

> **Status: implemented** (`k1_push/mdp/`, `k1_push/push_cfgs.py`), not yet trained.
> `PUSH_PARENT_STEP = 504024`, HW3's `model_20999.pt` (the policy on the robot).

**Goal:** the baseline, plus random pushes that ramp up during training. The aim is a policy
that recovers from the kind of push a person gives with a stick.

Two push events run together:

| | **Trunk impulse** (main) | **Velocity kick** (secondary) |
|---|---|---|
| mjlab term | `apply_body_impulse`, wrapped in `k1_push/mdp/events.py` | `push_by_setting_velocity` (HW3's `push_robot`) |
| What it does | Force on the Trunk for 0.05–0.15 s, at chest height | Adds Δv to base velocity instantly |
| Physics | Friction, joint compliance, mass and tipping torque all act during the push | Bypasses contact and mass; whole robot jumps Δv |
| Why | Closest to a stick prod: finite duration, applied high on the body | Cheap, standard, adds variety (sudden, low-level disturbances) |
| Curriculum | Force ramps (below) | Fixed at HW3's ±0.28 m/s |

## Trunk impulse

Each push is **one 3D force vector**, held constant for the push duration and then zeroed. It is
built from four random draws:

| Draw | Range | Meaning |
|---|---|---|
| **Impulse** | curriculum (below) | How hard, in N·s. With a random duration (0.05–0.15 s), force = impulse ÷ duration |
| **Direction** | 0–360°, relative to the robot's heading | Which way the force points, seen from above. 0° = forward (shoved from behind), 90° = left, 180° = back, 270° = right |
| **Tilt** | ±20° | How far it angles up (+) or down (−) from level. Up unloads the feet (harder); down presses them into the ground (easier) |
| **Contact point** | 0–12 cm above trunk CoM, ±7 cm sideways | Where on the trunk it lands. Height makes it tip the robot; sideways makes it twist |

```
x = size · cos(tilt) · cos(direction)
y = size · cos(tilt) · sin(direction)
z = size · sin(tilt)
```

Direction splits the horizontal part between x and y. Tilt moves some of the push from
horizontal into z. Size (the force) scales everything.

**Why the trunk only.** That's where the stick goes on hardware. Per `k1.xml`, the trunk box runs
from the waist to shoulder height (shoulder joints are about 12 cm above the trunk CoM) and is
about 16 cm wide. Not the arms (the shoulder joint absorbs part of the push, which teaches the
robot something different), not the head (not part of the hardware tests), not the legs (a leg
hit is a trip, a different skill; see [Stretch](#stretch-trip-robustness)).

**Why sample direction and size separately** instead of x and y each in ±F: separate x/y
sampling makes diagonal pushes up to √2 stronger than straight ones, so a curriculum stage would
mean a different strength in each direction.

### Code

`trunk_impulse` in `k1_push/mdp/events.py` subclasses mjlab's `apply_body_impulse`. It keeps the
parent's timers and reset (which clears any push still on), and replaces how a push is sampled
and drawn: impulse and duration (force = impulse ÷ duration), direction relative to heading,
tilt, then contact point, with torque = offset × force. Every torch call carries a one-line
comment.

**Why ramp the impulse, not the force.** Our first version sampled force and duration
separately, so a push's impulse was their product. Only 11% of "50–300 N" pushes went over
30 N·s, and HW3 fell on 11% of them, so most stage-3 pushes were easy. Sampling the impulse
directly makes each stage mean what its table row says, and the sweep below shows impulse is
what decides a fall.

**Watching it.** In viser, each push is a magenta arrow ending at a **yellow dot**, where it
lands on the trunk. Arrow length is the impulse (2 cm per N·s, so 50 N·s = 1 m), and it shows
for as long as the push lasts. The Metrics tab (`k1_push/mdp/metrics.py`) plots, live for the
selected robot and 0 between pushes:

| Metric | What |
|---|---|
| `push_impulse` | N·s |
| `push_size` | force, N |
| `push_direction` | degrees the force points, relative to the robot: 0 = forward, 90 = left, 180 = back, 270 = right |
| `push_height` | cm above the trunk CoM (0–12) |
| `push_side` | cm sideways of the CoM, perpendicular to the push (±7) |
| `push_stage` | ramp stage, 0–3 |

The plots are off by default: tick them under "Select terms". In W&B the same names appear under
`Episode_Metrics/`: `push_impulse` and `push_size` are the biggest push per episode, the rest are
episode means. `K1_PUSH_STAGE=<0-3>` pins one stage in play. Playing a trained checkpoint
without it shows the stage that checkpoint had reached, but only after the first episode reset;
press **Reset Environment** to update it.

### Config and curriculum

Config in `push_env_cfg()` (`k1_push/push_cfgs.py`): `mode="step"` on the `Trunk` body,
duration 0.05–0.15 s, cooldown 3–6 s, tilt ±20°, contact point 0–12 cm up and ±7 cm sideways.

The impulse curriculum, with HW3's fall rate per push (256 robots, one push each, 2 s to fall):

| Stage | Steps from run start | Impulse | Force (÷ 0.05–0.15 s) | HW3 falls |
|---|---|---|---|---|
| 0 | 0 | 5–20 N·s | 33–400 N | 1/256 (0%) |
| 1 | 1000 × 24 | 10–30 N·s | 67–600 N | 29/256 (11%) |
| 2 | 3000 × 24 | 15–40 N·s | 100–800 N | 85/256 (33%) |
| 3 | 6000 × 24 | 20–50 N·s | 133–1000 N | 139/256 (54%) |

Stage 0 is what HW3 already survives. Stage 3 knocks HW3 over about half the time: hard, but
not hopeless, so PPO still has something to learn from.

**Where the impulse levels come from:** a sweep on the HW3 checkpoint. 64 robots each got one
trunk push of a fixed size, and we counted falls in the next 2 s:

| Push | Impulse | HW3 falls |
|---|---|---|
| 160 N × 0.1 s | 16 N·s | 0/64 |
| 200 N × 0.1 s | 20 N·s | 1/64 |
| 300 N × 0.1 s | 30 N·s | 25/64 |
| 200 N × 0.15 s | 30 N·s | 28/64 |
| 300 N × 0.15 s | 45 N·s | 46/64 |
| 400–800 N | 40–120 N·s | 41–51/64 (levels off) |

HW3 already handles about 20 N·s, because its reset kicks go up to 1 m/s (≈ 20 N·s on the
19.7 kg K1). Equal impulses give about equal falls (rows 3 and 4), so impulse is the number to
ramp and report. Going much past 50 N·s isn't useful. That's a 2.5 m/s speed change on a 20 kg
robot, past what stepping can catch (capture point ≈ 0.5 m away), and falls level off anyway.
The sweep scripts are to become the sim benchmark ([04](04_push_benchmark.md)).

## Velocity kick

HW3's `push_robot` comes in from the baseline, unchanged in size: ±0.28 m/s in x/y, with
HW3's small z/roll/pitch/yaw ranges. The interval is lengthened from HW3's 1.5–4 s so the two push
sources don't stack too often. It has no curriculum; the impulse carries the ramp.

## Push curriculum

mjlab has step-staged curricula for rewards and terminations but **none for events**.
`event_param_curriculum` in `k1_push/mdp/curriculums.py` sets the event's `impulse_range` from the
stage table, and logs `stage` and `steps` to W&B under `Curriculum/push_strength/`. It works
because `trunk_impulse` reads `impulse_range` on every step.

**Resume gotcha, and the fix.** mjlab saves `common_step_counter` in each checkpoint and restores
it on load, so a fine-tune from HW3 starts at HW3's final count. Counting "from the first step
the curriculum sees" doesn't work: the env's first reset happens before the checkpoint loads
(counter 0), and every 4 h wall-time resume would restart the ramp. Instead the curriculum
counts from a fixed `start_step`: the **parent checkpoint's** counter, `PUSH_PARENT_STEP` in
`push_cfgs.py`. All jobs in the run share it, so the ramp starts at 0 on the fine-tune and
carries on across resumes.

- Get it with `uv run python scripts/checkpoint_step.py <parent>.pt`, and commit it with the
  run (it's part of the run's provenance).
- If it's left at 0 on a fine-tune, the ramp would jump to the last stage. The curriculum
  warns once when that happens, and W&B shows `stage = 3` at iteration 1.

**Alternative: success-based ramp (the task board's B2).** Raise the force when the fraction of
pushes survived passes a threshold (e.g. 80%), and lower it below 50%. It adapts to the policy,
but makes the schedule seed-dependent and harder to compare across seeds. **Recommendation:
step-based**, and try success-based only if step-based stalls.

## Watch for

- **Standing-still collapse** (`CLAUDE.md`): track velocity-tracking error on nonzero commands
  in W&B. If it rises as push strength rises, raise the tracking weight or add a stand-still
  penalty, one change at a time.
- `fell_over` terminations per push stage, logged as a metric.

## Checks (passing)

- `run.py check`: versus the baseline, only `events["trunk_impulse"]`, the `push_robot`
  interval, `curriculum["push_strength"]` and the push metrics differ; impulse stages increase;
  tilt within ±30°; same PPO and runner.
- `tests/smoke_env.py --task K1-Push-Flat-v0`: builds and steps; sizes match HW3.
- `tests/push_events.py`: 100 sim steps with frequent pushes. Every push's impulse, force
  (= impulse ÷ duration) and tilt are in range; torque equals contact point × force, and the
  contact point matches the logged height and side; envs with no push have zero force; every
  metric reads the live push; all 4 stages switch at the right steps from `start_step`; reset
  clears pushes and their logs.

## Stretch: trip robustness

Not in scope for now. The hardware tests have no trips, and a force on the foot doesn't behave
like a trip. If time allows after the Nov 14 freeze, the cheap version is training on the
vendored rough-terrain config (`booster_k1_rough_env_cfg`, bumps up to 10 cm). It needs no new
code.

## Open questions

- Contact-point ranges: measure where the stick actually hits on the robot.
- Why do 20–30% of robots survive even 120 N·s? Probably upward tilt or pushes from some
  directions; check with the `push_direction` plot in viser before the benchmark.
