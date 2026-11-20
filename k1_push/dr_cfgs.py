"""Push + domain randomization: K1-Push-DR-Flat-v0 and K1-Push-DR-Adaptive-Flat-v0.

K1-Push-Flat-v0 with wider physics randomization, so the policy has to recover from pushes even
when the robot isn't exactly the simulated one. Proposal items: mass, friction, motor strength,
control latency (architecture/03_domain_randomization.md).

Every range here CONTAINS HW3's range (a superset): an existing range is only ever widened.
`run.py check` verifies that, and that nothing else differs from the push task.

The push curriculum is the push task's, held at stage 1 (10-30 N·s): training on the harder
stages made the push-trained policy worse at every level (PROGRESS.md, Nov 2), and stage1 is the
policy we deploy, so the DR policy is trained to the same point for a like-for-like comparison.

K1-Push-DR-Adaptive-Flat-v0 puts the same DR on the readiness-based push ladder (adaptive_cfgs.py).
Held at 10-30 N·s, the DR policy survived ~97% of its training pushes and stopped improving
(Nov 16), so this task lets the push grow again, but only as fast as the robot survives it.
"""
import dataclasses
from copy import deepcopy

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .adaptive_cfgs import push_adaptive_env_cfg
from .push_cfgs import push_env_cfg

# DR ranges (03_domain_randomization.md). HW3 values in comments.
DR_FOOT_FRICTION = (0.4, 1.25)        # HW3 0.75-1.25 (absolute, both feet shared)
DR_PD_GAIN_SCALE = (0.7, 1.3)         # HW3 x0.8-1.2, kp and kd
DR_TRUNK_COM_SHIFT_M = 0.07           # HW3 +-5 cm
DR_TRUNK_MASS_SCALE = (0.9, 1.3)      # new: trunk payload (point mass at the CoM)
DR_EFFORT_LIMIT_SCALE = (0.8, 1.0)    # new: real motors rarely beat spec
DR_MAX_DELAY_STEPS = 10               # HW3 2-8 physics steps (10-40 ms) -> 2-10 (10-50 ms)
DR_PUSH_STAGES = 2                    # push curriculum held at stage 1 (10-30 N·s)

# Existing HW3 randomization events this task widens (names in the Booster K1 factory).
WIDENED_EVENTS = ("foot_friction", "pd_gains", "trunk_inertia")
NEW_EVENTS = ("trunk_payload", "effort_limits")


def _widen(old, new):
    """Smallest range containing both: DR never narrows a range."""
    return (min(old[0], new[0]), max(old[1], new[1]))


def _widen_ranges(old, new):
    """Same as _widen, for a (lo, hi) pair or a {axis: (lo, hi)} dict."""
    if isinstance(old, dict):
        return {k: _widen(v, new) for k, v in old.items()}
    return _widen(old, new)


def _require(cfg, name):
    if name not in cfg.events:
        raise KeyError(f"DR expects the HW3 event '{name}'; events here: {sorted(cfg.events)}")
    return cfg.events[name]


def _widen_com_shift(params, half_width):
    """Widen the trunk CoM shift of a pseudo_inertia event (t_range, or t1/t2/t3_range)."""
    new = (-half_width, half_width)
    keys = [k for k in ("t_range", "t1_range", "t2_range", "t3_range") if params.get(k) is not None]
    if not keys:
        raise KeyError(f"trunk_inertia has no CoM shift range; its params: {sorted(params)}")
    for k in keys:
        params[k] = _widen(params[k], new)


def _widen_latency(cfg, max_lag):
    """Raise delay_max_lag on every delayed actuator of the robot (an actuator setting, not an event)."""
    robot = deepcopy(cfg.scene.entities["robot"])  # don't touch a cfg shared with other tasks
    actuators = robot.articulation.actuators
    if not any(a.delay_max_lag > 0 for a in actuators):
        raise ValueError("No actuator has a command delay; expected HW3's 2-8 step delay")
    robot.articulation = dataclasses.replace(
        robot.articulation,
        actuators=tuple(
            dataclasses.replace(a, delay_max_lag=max(a.delay_max_lag, max_lag)) if a.delay_max_lag > 0 else a
            for a in actuators
        ),
    )
    cfg.scene.entities["robot"] = robot


def apply_dr(cfg):
    """Widen the physics randomization of a push task cfg in place (see the module docstring)."""

    # Friction: lower bound down to 0.4 (slippery floors).
    friction = _require(cfg, "foot_friction")
    friction.params["ranges"] = _widen_ranges(friction.params["ranges"], DR_FOOT_FRICTION)

    # Motor strength (1/2): PD gains x0.7-1.3.
    gains = _require(cfg, "pd_gains")
    gains.params["kp_range"] = _widen(gains.params["kp_range"], DR_PD_GAIN_SCALE)
    gains.params["kd_range"] = _widen(gains.params["kd_range"], DR_PD_GAIN_SCALE)

    # Mass (1/2): trunk CoM shift +-7 cm.
    trunk = _require(cfg, "trunk_inertia")
    _widen_com_shift(trunk.params, DR_TRUNK_COM_SHIFT_M)

    # Mass (2/2): trunk payload x0.9-1.3. Runs after trunk_inertia (dict order), so the mass is
    # default x this; inertia keeps trunk_inertia's draw (a payload at the CoM adds none).
    cfg.events["trunk_payload"] = EventTermCfg(
        mode="startup",
        func=dr.body_mass,
        params={
            "asset_cfg": deepcopy(trunk.params.get("asset_cfg", SceneEntityCfg("robot", body_names=("Trunk",)))),
            "ranges": DR_TRUNK_MASS_SCALE,
            "operation": "scale",
        },
    )

    # Motor strength (2/2): torque limits x0.8-1.0 on every actuator.
    cfg.events["effort_limits"] = EventTermCfg(
        mode="startup",
        func=dr.effort_limits,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "effort_limit_range": DR_EFFORT_LIMIT_SCALE,
            "operation": "scale",
        },
    )

    # Latency: 10-50 ms.
    _widen_latency(cfg, DR_MAX_DELAY_STEPS)
    return cfg


def push_dr_env_cfg(play=False):
    cfg = apply_dr(push_env_cfg(play=play))

    # Push curriculum held at stage 1 (absent in play when K1_PUSH_STAGE pins a level).
    if "push_strength" in cfg.curriculum:
        stages = cfg.curriculum["push_strength"].params["stages"]
        cfg.curriculum["push_strength"].params["stages"] = stages[:DR_PUSH_STAGES]
    return cfg


def push_dr_adaptive_env_cfg(play=False):
    """DR physics + survival-gated push ladder + fall penalty."""
    return apply_dr(push_adaptive_env_cfg(play=play))
