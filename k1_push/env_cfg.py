"""Project baseline: the HW3 walker at half speed. The HW3 rewards themselves are withheld (see hw3/)."""
from .hw3 import course_env_cfg


# Project baseline: HW3, slowed to half of HW3's final training speeds. HW3's small velocity
# kicks (push_robot) stay in. Push tests on hardware run at <= 0.4 m/s, set at deployment.
COMMAND_SPEED_FRACTION = 0.5
COMMAND_CAP = dict(lin_vel_x=(-0.75, 0.875), lin_vel_y=(-0.875, 0.875), ang_vel_z=(-0.75, 0.75))
BASELINE_REMOVED_CURRICULA = ("command_vel",)  # would ramp commands up to 1.75 m/s


def baseline_env_cfg(play=False):
    cfg = course_env_cfg(play=play)
    for name in BASELINE_REMOVED_CURRICULA:
        cfg.curriculum.pop(name)
    # Same cap in play, where the Flat factory would otherwise allow 2.5 m/s.
    for name, value in COMMAND_CAP.items():
        setattr(cfg.commands["twist"].ranges, name, value)
    return cfg
