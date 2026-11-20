"""Push-trained task: the baseline plus trunk impulses on a curriculum."""
import os
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from .env_cfg import baseline_env_cfg
from .mdp import event_param_curriculum, push_stage, push_value, trunk_impulse
from .mdp.events import PUSH_LOGS

ITERATION = 24  # env steps per PPO iteration (num_steps_per_env)
# Impulse of the trunk push (N·s), ramped by training steps from the parent checkpoint. Each
# push picks an impulse and a duration; force = impulse / duration. Measured on HW3 (one push,
# 64 robots): falls start near 20 N·s, ~40% fall at 30 N·s, ~70% at 45 N·s.
PUSH_IMPULSE_STAGES = (
    (0, (5.0, 20.0)),
    (1000 * ITERATION, (10.0, 30.0)),
    (3000 * ITERATION, (15.0, 40.0)),
    (6000 * ITERATION, (20.0, 50.0)),
)
# The 4 fixed test levels for scripts/eval_push_falls.py and stage_checkpoints.py.
TEST_STAGES = tuple(impulse for _, impulse in PUSH_IMPULSE_STAGES)
# common_step_counter saved in the parent checkpoint (scripts/checkpoint_step.py prints it):
# HW3's model_20999.pt (Course-Booster-K1-Rewards, the policy on the robot).
PUSH_PARENT_STEP = 504024
# Play only: K1_PUSH_STAGE=<0-3> pins the push impulse to one stage, to watch it in viser.
PLAY_STAGE_ENV = "K1_PUSH_STAGE"
PUSH_ROBOT_INTERVAL_S = (3.0, 6.0)  # HW3 kicks every 1.5-4 s; spaced out so pushes don't stack


def push_env_cfg(play=False):
    cfg = baseline_env_cfg(play=play)
    cfg.events["trunk_impulse"] = EventTermCfg(
        func=trunk_impulse,
        mode="step",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",)),
            "impulse_range": PUSH_IMPULSE_STAGES[0][1],
            "duration_s": (0.05, 0.15),  # stick-prod contact time
            "cooldown_s": (3.0, 6.0),  # time to recover between pushes
            "tilt_deg": (-20.0, 20.0),
            "height_range": (0.0, 0.12),  # m above trunk CoM, up to shoulder height
            "lateral_range": (-0.07, 0.07),  # m off-center, inside the 16 cm trunk
        },
    )
    cfg.events["push_robot"].interval_range_s = PUSH_ROBOT_INTERVAL_S
    cfg.curriculum["push_strength"] = CurriculumTermCfg(
        func=event_param_curriculum,
        params={
            "event_name": "trunk_impulse",
            "stages": [{"step": step, "params": {"impulse_range": impulse}}
                       for step, impulse in PUSH_IMPULSE_STAGES],
            "start_step": PUSH_PARENT_STEP,
        },
    )
    # Live per-env plots in viser's Metrics tab. In W&B: biggest push per episode (size,
    # impulse), and the episode mean of the rest.
    for name in PUSH_LOGS:
        cfg.metrics[name] = MetricsTermCfg(func=push_value, params={"name": name},
                                           reduce="max" if name in ("push_size", "push_impulse") else "mean")
    cfg.metrics["push_stage"] = MetricsTermCfg(
        func=push_stage, params={"impulse_stages": [i for _, i in PUSH_IMPULSE_STAGES]}, reduce="last")
    stage = os.environ.get(PLAY_STAGE_ENV) if play else None
    if stage is not None:
        cfg.curriculum.pop("push_strength")
        cfg.events["trunk_impulse"].params["impulse_range"] = PUSH_IMPULSE_STAGES[int(stage)][1]
    return cfg
