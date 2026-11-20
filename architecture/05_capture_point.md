# 05 · Capture-point reward ablation: `K1-Push-CP-Flat-v0`

> **Status: draft, pending approval.** Optional. The proposal schedules it for Nov 18–20; to
> train in time, it must be submitted by Nov 9.

**Goal:** test whether an explicit hint about *where to step* (Pratt et al. 2006, proposal [8])
improves push recovery over pushes alone.

## The term

The instantaneous capture point, using a linear inverted pendulum:

```
ξ = c_xy + v_xy / ω,   ω = sqrt(g / z_c)
```

- `c_xy`, `v_xy`: CoM position and velocity in the plane, from `robot.data.root_com_pose_w` /
  `root_com_vel_w`. Verify that these are whole-body subtree CoM, not root-link CoM.
- `z_c`: CoM height, either live or a fixed nominal for a stable ω.

Reward, in `k1_push/rewards.py`:

```
r_cp = exp(-‖ξ − p_support‖² / σ²)
```

- `p_support` is the centroid of the feet currently in contact (from `feet_ground_contact`);
  with no contact, use the last contact point.
- Proposed σ = 0.1 m and a small positive weight (start at 0.5), so it guides recovery without
  dominating tracking.
- **Gate it to after a push:** active for 1 s after each push, otherwise 0, so normal walking
  isn't affected. The push event has to record a per-env "time since push".

## Experiment

- `push_cp_env_cfg()` = `push_env_cfg()` + the `capture_point` reward. Nothing else differs, so
  `check.py` asserts exactly that.
- Fine-tune from the push-trained checkpoint, seed 0. Compare against push-trained with the
  [04](04_push_benchmark.md) sweep.
- Deploy on hardware (Deploy 4) only if sim shows a clear gain.

## Relation to the task board

The board's C2 ("three post-push recovery terms, ablation only") is the same idea in a broader
form. If the team wants more than capture-point, each extra term is another run (another 5 days),
so pick at most one or two.

## Open questions

- Fixed or live `z_c`?
- Is centroid-of-contacts the right target, or the nearest stance foot?
