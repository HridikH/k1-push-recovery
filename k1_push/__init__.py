"""Imported explicitly by the lab launcher, in the isolated Booster environment."""
import mjlab.tasks  # Populate upstream task registrations first.
from mjlab.tasks.registry import register_mjlab_task
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import booster_k1_ppo_runner_cfg
from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from .env_cfg import baseline_env_cfg
from .hw3 import course_env_cfg
from .push_cfgs import push_env_cfg
from .adaptive_cfgs import push_adaptive_env_cfg
from .dr_cfgs import push_dr_adaptive_env_cfg, push_dr_env_cfg

WANDB_PROJECT = "no_fall_guys"

for task_id, candidate in (
    ("Course-Booster-K1-Rewards", False),
    ("Course-Booster-K1-Rewards-Candidate", True),
):
    agent = booster_k1_ppo_runner_cfg()
    agent.experiment_name = "course_k1_rewards" + ("_candidate" if candidate else "")
    register_mjlab_task(
        task_id=task_id,
        env_cfg=course_env_cfg(candidate=candidate),
        play_env_cfg=course_env_cfg(play=True, candidate=candidate),
        rl_cfg=agent,
        runner_cls=BoosterOnPolicyRunner,
    )

# Project tasks: same PPO and runner as HW3, own log folder and W&B project.
for task_id, experiment, make_cfg in (
    ("K1-Velocity-Flat-v0", "k1_velocity_baseline", baseline_env_cfg),
    ("K1-Push-Flat-v0", "k1_push_flat", push_env_cfg),
    ("K1-Push-Adaptive-Flat-v0", "k1_push_adaptive", push_adaptive_env_cfg),
    ("K1-Push-DR-Flat-v0", "k1_push_dr", push_dr_env_cfg),
    ("K1-Push-DR-Adaptive-Flat-v0", "k1_push_dr_adaptive", push_dr_adaptive_env_cfg),
):
    agent = booster_k1_ppo_runner_cfg()
    agent.experiment_name = experiment
    agent.wandb_project = WANDB_PROJECT
    register_mjlab_task(
        task_id=task_id,
        env_cfg=make_cfg(),
        play_env_cfg=make_cfg(play=True),
        rl_cfg=agent,
        runner_cls=BoosterOnPolicyRunner,
    )
