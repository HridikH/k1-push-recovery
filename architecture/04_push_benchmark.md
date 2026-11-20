# 04 · Sim push benchmark: `scripts/eval_push_sweep.py`

> **Status: draft, pending approval. Low priority:** the focus is getting a push-recoverable
> policy (see [02](02_push_training.md)). Keep this minimal: enough to compare the three
> policies at the midpoint and in the report.

**Goal:** the proposal's headline sim number, the **maximum recoverable push impulse (N·s) from
the front, back, left and right**, for every policy and seed.

## How the push is applied

The same trunk-impulse mechanism used in training ([02](02_push_training.md)), with a fixed
direction and size instead of random sampling: a constant force `F = J / duration` on the
Trunk, at the same chest-height offset, along the robot's front/back/left/right (yaw frame).
Fixed duration 0.1 s. The impulse is real physics, so the N·s lines up with the proposal's
"external forces on the torso".

## Protocol

For each policy × seed × direction × impulse level:

1. Spawn N = 512 envs on flat ground, observation noise off, nominal physics (DR off).
2. Command walking at 0.2 m/s forward. (Open question: also test standing?)
3. Let the gait settle for 3 s, then push at a random gait phase, each env drawn independently.
4. **Recovered** = no `fell_over` or `illegal_contact` within 3 s after the push.
5. Record survival rate, recovery time (until base velocity is back within tolerance of the
   command), and the number of steps taken.

Impulse levels: 0 to 25 N·s in 2.5 N·s steps (11 levels). **Max recoverable impulse** for a
direction is the largest level with ≥ 90% survival.

Size: 3 policies × 3 seeds × 4 directions × 11 levels × 512 envs, each about 6 s of sim time,
which should fit the proposal's ~10 GPU-hours.

## Outputs

- `results/push_sweep/<policy>-seed<k>.csv`: one row per (direction, level) with survival rate,
  mean recovery time and steps.
- Plots: survival vs impulse, one line per policy, one panel per direction, with the
  max-recoverable impulse marked. Polar plot of max impulse per direction. All plots show all
  three policies (`CLAUDE.md` rule).
- Second pass with DR ranges applied at eval, for the DR comparison in [03](03_domain_randomization.md).

## Sanity checks before trusting numbers

- Impulse 0 gives about 100% survival for every policy.
- Survival is monotonically non-increasing in impulse (apart from noise).
- Run the sweep on the HW3 checkpoint first (Oct 31–Nov 3), so the script is proven before the
  midpoint.

## Open questions

- Push height on the trunk: CoM, or chest height where the stick hits on hardware?
- Is 3 s recovery window and 90% threshold right?
