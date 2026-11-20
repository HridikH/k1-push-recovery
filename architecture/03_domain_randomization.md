# 03 · Domain randomization: `K1-Push-DR-Flat-v0`

> **Status: draft, pending approval.**

**Goal:** push-trained, plus wider physics randomization, so the hardware gap shrinks. The
proposal commits to randomizing **mass, friction, motor strength and control latency**.

## What HW3 already randomizes

All of this stays in all three policies (D4). DR widens it.

| Quantity | HW3 today | Where |
|---|---|---|
| Foot friction | 0.75–1.25 (abs, both feet shared) | `events["foot_friction"]` |
| PD gains | ×0.8–1.2 kp and kd | `events["pd_gains"]` |
| Trunk mass/inertia, CoM | ±5% (alpha), CoM shift ±5 cm | `events["trunk_inertia"]` |
| Limb mass/inertia, CoM | ±5%, ±2.5 cm | `events["limb_inertia"]` |
| Encoder bias | ±0.015 rad | `events["encoder_bias"]` |
| Ground contact softness | solref/solimp ranges | `events["terrain_contact"]` |
| **Command latency** | 2–8 physics steps = 10–40 ms, hold prob 0.3 | `ACTUATOR_DELAY`, `k1_constants.py` |
| Motor strength | not randomized | — |

## DR changes (proposed)

| Proposal item | Change | mjlab term |
|---|---|---|
| Mass | Add trunk payload: trunk mass ×0.9–1.3. Widen trunk CoM shift to ±7 cm | `dr.body_mass` (new event), `trunk_inertia` params |
| Friction | 0.4–1.25 | `foot_friction` params |
| Motor strength | Torque limits ×0.8–1.0 (real motors rarely beat spec) | `dr.effort_limits` (new event) |
| Motor strength | PD gains ×0.7–1.3 | `pd_gains` params |
| Latency | Widen to 2–12 physics steps (10–60 ms) | actuator cfg `delay_max_lag` |

## Implementation notes

- All new and widened events stay `mode="startup"`: each env gets one physics draw for the
  whole run. That matches HW3 and keeps the speed cost at zero.
- **Latency is an actuator setting, not an event.** `push_dr_env_cfg()` has to rebuild the robot
  entity cfg with a different delay, overriding `cfg.scene.entities["robot"]` from `k1_push`,
  without editing the vendor. Check that `get_k1_robot_cfg()` lets us override actuator fields
  after construction; if not, wrap it.
- `body_mass` leaves inertia unchanged (mjlab warns about this). Fine for a payload; don't also
  scale it in `trunk_inertia`.

## Checks (`check.py`)

- Versus push-trained, only the DR events and the actuator delay differ.
- Every DR range contains the HW3 range, so DR is a superset.

## Evaluation

[04](04_push_benchmark.md) runs the push sweep twice: on nominal physics, and with DR ranges
applied at eval. DR should cost little on nominal and win on randomized physics.

## Open questions

- Is the Booster deploy loop's real latency known? If it's above 40 ms, widen further.
- Is ×0.8–1.0 torque the right direction, or should we allow ×1.1?
