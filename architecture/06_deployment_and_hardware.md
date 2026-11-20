# 06 · Deployment and hardware trials

> **Status: draft, pending approval.**

**Goal:** get each policy onto the K1 safely, and record push trials in a form that lines up
with the sim benchmark.

## Export

- The velocity runner already exports ONNX alongside checkpoints (mjlab
  `tasks/velocity/rl/runner.py`), and Booster's `exporter_utils.attach_base_metadata` adds the
  robot metadata the deploy tooling expects. Verify both on the HW3 checkpoint.
- `scripts/export_policy.py`: given a checkpoint (local path or W&B run), writes
  `exports/<task>-seed<k>-<iter>.onnx`. It prints the obs/action ordering, the command
  ranges, the action scale and the default joint positions, so they can be checked against
  the robot config.
- **Pre-deploy checklist**, for every deploy:
  1. obs and action ordering match the robot (board task A10);
  2. the deploy command range is capped at 0.4 m/s forward (training goes up to 0.875 m/s,
     so this cap is the hardware safety rule);
  3. play the exact ONNX in sim and watch it in viser;
  4. robot on the gantry, spotter present.

## Deployments

| # | Policy | When | Exit criterion |
|---|---|---|---|
| 0 | HW3 | Oct 28–Nov 3 | Export → robot → logging works end to end |
| 1 | Baseline | Nov 4–5 | Walks on gantry at the 0.4 m/s deploy cap; push levels calibrated |
| 2 | Push-trained | Nov 6–13 | Push trials logged |
| 3 | Push + DR | Nov 14–17 | Push trials logged |
| 4 | Capture-point (optional) | Nov 18–20 | Push trials logged |
| Final | All three, frozen | Nov 30–Dec 3 | 108 trials |

## Push protocol (`hardware/README.md`)

- **Tool:** foam-padded stick. **Robot:** on the gantry. **Directions:** front, back, left,
  right, at chest height.
- **Levels:** light, medium and hard are calibrated on the **baseline** in Deploy 1, then never
  changed. The proposal calls the levels "slightly arbitrary". To make them repeatable, fix the
  stick's swing distance or drop height per level and write it down, with a photo of the setup.
- Robot command during trials: walk in place or forward at 0.2 m/s, the same as the sim sweep.
- **Grid:** 3 policies × 4 directions × 3 levels × 3 repeats = 108 trials.

## Trial logging

Per the proposal, each trial records about 10 s of joint positions/velocities, IMU and
commanded actions, plus a phone video.

`hardware/trials.csv`, filled in the same day as the trial:

```
date,policy,seed,checkpoint,direction,level,repeat,outcome,recovery_steps,log_file,video_file,notes
```

`outcome` ∈ {recovered, fell, caught_by_gantry}. Logs and videos go to the team Google Drive,
with logs also copied to the Delta project dir. `log_file` and `video_file` are the Drive names.

## Open questions

- Which Booster tool records joint/IMU logs on the robot, and in what format?
- Who is the spotter and who pushes, for each session (board: A exports, B pushes, C records)?
