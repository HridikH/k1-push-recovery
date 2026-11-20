"""Push metrics: live plots in viser's Metrics tab, Episode_Metrics/* in W&B."""
import torch


def push_value(env, name, event_name="trunk_impulse"):
    """One value of the push on now, per env, 0 between pushes.

    name is a trunk_impulse attribute: push_size (N), push_impulse (N·s), push_direction (deg),
    push_height or push_side (cm from the trunk CoM).
    """
    return getattr(env.event_manager.get_term_cfg(event_name).func, name)


def push_stage(env, impulse_stages, event_name="trunk_impulse"):
    """Curriculum stage the push impulse is at (0, 1, ...), the same for every env.

    Read off the event's current impulse_range, so it also works when play pins a stage.
    """
    impulse_range = env.event_manager.get_term_cfg(event_name).params["impulse_range"]
    stages = [tuple(s) for s in impulse_stages]
    current = tuple(impulse_range)
    stage = stages.index(current) if current in stages else -1  # -1: pinned to a test level
    return torch.full((env.num_envs,), float(stage), device=env.device)  # stage, one per env
