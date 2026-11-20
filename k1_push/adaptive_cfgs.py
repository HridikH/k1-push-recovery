"""Readiness-based push task: K1-Push-Flat-v0, but the push only gets stronger once survived.

The fixed-schedule ramp (push_cfgs.py) made the policy worse once it reached 15-40 N·s: too
many training pushes couldn't be survived, and falls in training never came down. Here the push
climbs a fine ladder from 5-20 to 20-50 N·s one step at a time, and only when the robot survives
at least SURVIVE_UP of the pushes at the current step (it steps back down below SURVIVE_DOWN).
A fall penalty makes falling cost more than just the reward it would have earned afterwards.
"""
import os
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from .mdp import adaptive_push_curriculum, tracked_trunk_impulse
from .push_cfgs import ITERATION, PLAY_STAGE_ENV, TEST_STAGES, push_env_cfg


def _ladder(levels, substeps=4):
    """The 4 test levels plus evenly spaced steps between them (13 levels for 4 test levels)."""
    out = [tuple(levels[0])]
    for (lo0, hi0), (lo1, hi1) in zip(levels, levels[1:]):
        for k in range(1, substeps + 1):
            f = k / substeps
            out.append((round(lo0 + f * (lo1 - lo0), 2), round(hi0 + f * (hi1 - hi0), 2)))
    return tuple(out)


# 5-20, 6.25-22.5, 7.5-25, 8.75-27.5, 10-30, ... 20-50 N·s; the test levels are 0, 4, 8, 12.
PUSH_LADDER = _ladder(TEST_STAGES)
SURVIVE_UP = 0.85      # step up when at least 85% of pushes at this level are survived
SURVIVE_DOWN = 0.70    # step down below 70%: both earlier runs degraded when held where ~60-70% were survived
MIN_PUSHES = 3000      # pushes counted before a decision (~7 iterations at 4096 envs, ~27 at 1024)
DWELL_ITERS = 200      # iterations at a level before the next decision
FALL_PENALTY_WEIGHT = -400.0  # x 0.02 s step = -8 per fall (about doubles what a fall costs)
STATE_ENV = "K1_PUSH_STATE"   # path of the JSON file that keeps the level across job resumes
START_LEVEL_ENV = "K1_PUSH_START_LEVEL"  # ladder level a NEW run starts at (resumes use the state file)


def push_adaptive_env_cfg(play=False):
    cfg = push_env_cfg(play=play)
    cfg.events["trunk_impulse"].func = tracked_trunk_impulse
    cfg.curriculum.pop("push_strength", None)
    cfg.metrics["push_stage"].params["impulse_stages"] = list(PUSH_LADDER)  # shows the ladder level
    cfg.rewards["fall_penalty"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=FALL_PENALTY_WEIGHT)
    if play and os.environ.get(PLAY_STAGE_ENV) is not None:
        return cfg  # push_env_cfg already pinned a test level
    start = 0 if play else int(os.environ.get(START_LEVEL_ENV, "0"))
    assert 0 <= start < len(PUSH_LADDER), f"{START_LEVEL_ENV}={start} is off the ladder"
    cfg.events["trunk_impulse"].params["impulse_range"] = PUSH_LADDER[start]
    cfg.curriculum["push_adaptive"] = CurriculumTermCfg(
        func=adaptive_push_curriculum,
        params={
            "event_name": "trunk_impulse",
            "ladder": [list(r) for r in PUSH_LADDER],
            "up": SURVIVE_UP,
            "down": SURVIVE_DOWN,
            "min_pushes": MIN_PUSHES,
            "dwell_steps": DWELL_ITERS * ITERATION,
            "state_file": "" if play else os.environ.get(STATE_ENV, ""),  # play never writes it
            "start_level": start,
        },
    )
    return cfg
