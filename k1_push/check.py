"""Login-node checks: no simulation or training."""
import argparse
import dataclasses
from dataclasses import fields, is_dataclass
import json
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from booster_mjlab.robots.booster_k1.k1_constants import get_k1_robot_cfg
from mjlab.entity import Entity
from .hw3 import STUDENT_TERMS, STUDENT_BASELINE_TERMS, CANDIDATE_OMISSIONS, rewards
from .env_cfg import COMMAND_CAP, COMMAND_SPEED_FRACTION, BASELINE_REMOVED_CURRICULA
from .push_cfgs import PUSH_IMPULSE_STAGES, PUSH_ROBOT_INTERVAL_S
from .mdp.events import PUSH_LOGS

BASELINE = "Mjlab-Velocity-Flat-Booster-K1"
TEACHING = "Course-Booster-K1-Rewards"
CANDIDATE = TEACHING + "-Candidate"
PROJECT_BASELINE = "K1-Velocity-Flat-v0"
PUSH = "K1-Push-Flat-v0"
ADAPTIVE = "K1-Push-Adaptive-Flat-v0"
DR = "K1-Push-DR-Flat-v0"
DR_ADAPTIVE = "K1-Push-DR-Adaptive-Flat-v0"


def check_project_baseline():
    """K1-Velocity-Flat-v0 differs from HW3 only by the command cap (no speed curriculum)."""
    for play in (False, True):
        hw3 = load_env_cfg(TEACHING, play=play)
        project = load_env_cfg(PROJECT_BASELINE, play=play)
        assert "push_robot" in project.events, "Baseline should keep HW3's velocity kicks"
        assert not set(BASELINE_REMOVED_CURRICULA) & set(project.curriculum), "Speed curriculum left in"
        final_stage = hw3.curriculum["command_vel"].params["velocity_stages"][-1]
        ranges = project.commands["twist"].ranges
        for name, value in COMMAND_CAP.items():
            assert tuple(getattr(ranges, name)) == value, name
            expected = tuple(COMMAND_SPEED_FRACTION * v for v in final_stage[name])
            assert value == expected, f"{name} cap is not {COMMAND_SPEED_FRACTION} of HW3's final stage"
        for name in BASELINE_REMOVED_CURRICULA:
            hw3.curriculum.pop(name)
        for name, value in COMMAND_CAP.items():
            setattr(hw3.commands["twist"].ranges, name, value)
        assert normalize(hw3) == normalize(project), "Baseline drifted from HW3 beyond the speed cap"
    reference = load_rl_cfg(TEACHING)
    agent = load_rl_cfg(PROJECT_BASELINE)
    agent.experiment_name, agent.wandb_project = reference.experiment_name, reference.wandb_project
    assert normalize(reference) == normalize(agent), "Baseline PPO drift"
    assert load_runner_cls(PROJECT_BASELINE) is load_runner_cls(TEACHING)


def check_push_task():
    """K1-Push-Flat-v0 = baseline + trunk impulse + its curriculum + spaced-out kicks."""
    for play in (False, True):
        base = load_env_cfg(PROJECT_BASELINE, play=play)
        push = load_env_cfg(PUSH, play=play)
        impulse = push.events.pop("trunk_impulse")
        assert impulse.mode == "step" and impulse.params["asset_cfg"].body_names == ("Trunk",)
        assert all(abs(t) <= 30 for t in impulse.params["tilt_deg"]), "tilt beyond 30°"
        stages = push.curriculum.pop("push_strength").params["stages"]
        assert impulse.params["impulse_range"] == stages[0]["params"]["impulse_range"]
        sizes = [s["params"]["impulse_range"] for s in stages]
        assert [s["step"] for s in stages] == [step for step, _ in PUSH_IMPULSE_STAGES]
        assert sizes == sorted(sizes) and all(lo < hi for lo, hi in sizes), "push sizes must ramp up"
        assert set(push.metrics) - set(base.metrics) == {*PUSH_LOGS, "push_stage"}
        for name in (*PUSH_LOGS, "push_stage"):
            push.metrics.pop(name)
        assert push.events["push_robot"].interval_range_s == PUSH_ROBOT_INTERVAL_S
        base.events["push_robot"].interval_range_s = PUSH_ROBOT_INTERVAL_S
        assert normalize(base) == normalize(push), "Push task drifted from the baseline"
    reference = load_rl_cfg(PROJECT_BASELINE)
    agent = load_rl_cfg(PUSH)
    agent.experiment_name = reference.experiment_name
    assert normalize(reference) == normalize(agent), "Push PPO drift"
    assert load_runner_cls(PUSH) is load_runner_cls(PROJECT_BASELINE)


def check_adaptive_task():
    """K1-Push-Adaptive-Flat-v0 = push task + survival-gated push ladder + fall penalty."""
    from .adaptive_cfgs import FALL_PENALTY_WEIGHT, PUSH_LADDER, SURVIVE_DOWN, SURVIVE_UP
    from .mdp.adaptive import tracked_trunk_impulse
    from .push_cfgs import TEST_STAGES
    ladder = [tuple(r) for r in PUSH_LADDER]
    assert ladder == sorted(ladder) and all(lo < hi for lo, hi in ladder), "ladder must ramp up"
    assert set(TEST_STAGES) <= set(ladder) and ladder[-1] == tuple(TEST_STAGES[-1])
    assert 0 < SURVIVE_DOWN < SURVIVE_UP < 1
    for play in (False, True):
        push = load_env_cfg(PUSH, play=play)
        adaptive = load_env_cfg(ADAPTIVE, play=play)
        fall = adaptive.rewards.pop("fall_penalty")
        assert fall.weight == FALL_PENALTY_WEIGHT < 0
        assert adaptive.events["trunk_impulse"].func is tracked_trunk_impulse
        curriculum = adaptive.curriculum.pop("push_adaptive")
        assert [tuple(r) for r in curriculum.params["ladder"]] == ladder
        assert (curriculum.params["state_file"] == "") if play else True, "play must not write state"
        push.curriculum.pop("push_strength")
        adaptive.events["trunk_impulse"].func = push.events["trunk_impulse"].func
        assert tuple(adaptive.events["trunk_impulse"].params["impulse_range"]) == ladder[0]
        adaptive.events["trunk_impulse"].params["impulse_range"] = push.events["trunk_impulse"].params["impulse_range"]
        adaptive.metrics["push_stage"].params = push.metrics["push_stage"].params
        assert normalize(push) == normalize(adaptive), "Adaptive task drifted from the push task"
    reference = load_rl_cfg(PUSH)
    agent = load_rl_cfg(ADAPTIVE)
    agent.experiment_name = reference.experiment_name
    assert normalize(reference) == normalize(agent), "Adaptive PPO drift"
    assert load_runner_cls(ADAPTIVE) is load_runner_cls(PUSH)


def _range_pairs(params):
    """Every (lo, hi) range in an event's params, keyed by param (and axis for dict ranges)."""
    out = {}
    for key, value in params.items():
        if isinstance(value, dict):
            for axis, r in value.items():
                if isinstance(r, (tuple, list)) and len(r) == 2:
                    out[(key, axis)] = tuple(r)
        elif isinstance(value, (tuple, list)) and len(value) == 2 and all(
                isinstance(v, (int, float)) for v in value):
            out[key] = tuple(value)
    return out


def check_dr_task():
    """K1-Push-DR-Flat-v0 = push task + wider DR (superset of HW3) + longer latency + push held at stage 1."""
    from .dr_cfgs import NEW_EVENTS, WIDENED_EVENTS, DR_PUSH_STAGES
    for play in (False, True):
        push = load_env_cfg(PUSH, play=play)
        dr_cfg = load_env_cfg(DR, play=play)
        for name in WIDENED_EVENTS:
            old, new = _range_pairs(push.events[name].params), _range_pairs(dr_cfg.events[name].params)
            assert set(old) == set(new), f"{name}: range params changed"
            for key in old:
                assert new[key][0] <= old[key][0] and new[key][1] >= old[key][1], \
                    f"{name}.{key}: DR range {new[key]} does not contain HW3's {old[key]}"
            assert new != old, f"{name}: DR did not widen anything"
            dr_cfg.events[name] = push.events[name]
        for name in NEW_EVENTS:
            assert dr_cfg.events.pop(name).mode == "startup", f"{name} must be a startup event"
        old_acts = push.scene.entities["robot"].articulation.actuators
        new_acts = dr_cfg.scene.entities["robot"].articulation.actuators
        assert len(old_acts) == len(new_acts)
        for a, b in zip(old_acts, new_acts):
            assert b.delay_min_lag == a.delay_min_lag and b.delay_max_lag >= a.delay_max_lag
            assert dataclasses.replace(b, delay_max_lag=a.delay_max_lag) == a, "actuator changed beyond latency"
        assert any(b.delay_max_lag > a.delay_max_lag for a, b in zip(old_acts, new_acts)), "latency not widened"
        dr_cfg.scene.entities["robot"] = push.scene.entities["robot"]
        if "push_strength" in push.curriculum:
            stages = push.curriculum["push_strength"].params["stages"]
            assert dr_cfg.curriculum["push_strength"].params["stages"] == stages[:DR_PUSH_STAGES]
            dr_cfg.curriculum["push_strength"] = push.curriculum["push_strength"]
        assert normalize(push) == normalize(dr_cfg), "DR task drifted from the push task beyond DR"
    reference = load_rl_cfg(PUSH)
    agent = load_rl_cfg(DR)
    agent.experiment_name = reference.experiment_name
    assert normalize(reference) == normalize(agent), "DR PPO drift"
    assert load_runner_cls(DR) is load_runner_cls(PUSH)


def check_dr_adaptive_task():
    """K1-Push-DR-Adaptive-Flat-v0 = adaptive task + exactly the DR task's physics randomization."""
    from .dr_cfgs import NEW_EVENTS, WIDENED_EVENTS
    for play in (False, True):
        adaptive = load_env_cfg(ADAPTIVE, play=play)
        dr_cfg = load_env_cfg(DR, play=play)
        both = load_env_cfg(DR_ADAPTIVE, play=play)
        for name in WIDENED_EVENTS + NEW_EVENTS:
            assert normalize(both.events[name]) == normalize(dr_cfg.events[name]), f"{name} differs from DR"
        assert normalize(both.scene.entities["robot"]) == normalize(dr_cfg.scene.entities["robot"]), "latency"
        for name in WIDENED_EVENTS:
            both.events[name] = adaptive.events[name]
        for name in NEW_EVENTS:
            both.events.pop(name)
        both.scene.entities["robot"] = adaptive.scene.entities["robot"]
        assert normalize(adaptive) == normalize(both), "DR-adaptive drifted from adaptive beyond DR"
    reference = load_rl_cfg(ADAPTIVE)
    agent = load_rl_cfg(DR_ADAPTIVE)
    agent.experiment_name = reference.experiment_name
    assert normalize(reference) == normalize(agent), "DR-adaptive PPO drift"
    assert load_runner_cls(DR_ADAPTIVE) is load_runner_cls(ADAPTIVE)


def normalize(obj):
    if is_dataclass(obj):
        return {f.name: normalize(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {str(k): normalize(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [normalize(v) for v in obj]
    if callable(obj):
        return obj.__module__ + ":" + obj.__qualname__
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", action="store_true", help="Print baseline config inventory")
    args = parser.parse_args()
    for name in (BASELINE, TEACHING, CANDIDATE, PROJECT_BASELINE, PUSH, ADAPTIVE, DR, DR_ADAPTIVE):
        assert name in list_tasks(), name
    for play in (False, True):
        baseline = load_env_cfg(BASELINE, play=play)
        teaching = load_env_cfg(TEACHING, play=play)
        candidate = load_env_cfg(CANDIDATE, play=play)
        expected_names = (set(baseline.rewards) - set(STUDENT_BASELINE_TERMS.values())) | set(STUDENT_TERMS)
        assert set(teaching.rewards) == expected_names
        assert set(candidate.rewards) == expected_names - set(CANDIDATE_OMISSIONS)
        for name in STUDENT_TERMS:
            assert teaching.rewards[name].func is getattr(rewards, name)
            assert candidate.rewards[name].func is getattr(rewards, name)
        for name in expected_names - set(STUDENT_TERMS):
            assert normalize(teaching.rewards[name]) == normalize(baseline.rewards[name]), name
        assert normalize(candidate.rewards) == normalize({k: v for k, v in teaching.rewards.items()
            if k not in CANDIDATE_OMISSIONS}), "Unexpected candidate reward drift"
        # Reward formulas/parameters/weights are the assignment's edit surface.
        teaching.rewards = baseline.rewards
        candidate.rewards = baseline.rewards
        assert normalize(baseline) == normalize(teaching), "Teaching non-reward MDP drift"
        assert normalize(baseline) == normalize(candidate), "Candidate non-reward MDP drift"
    for name in (TEACHING, CANDIDATE):
        reference = load_rl_cfg(BASELINE)
        agent = load_rl_cfg(name)
        agent.experiment_name = reference.experiment_name
        assert normalize(reference) == normalize(agent), "PPO drift"
        assert load_runner_cls(name) is load_runner_cls(BASELINE)
    check_project_baseline()
    check_push_task()
    check_adaptive_task()
    check_dr_task()
    check_dr_adaptive_task()
    model = Entity(get_k1_robot_cfg()).spec.compile()
    assert model.nu == 22 and model.nq == 29 and model.nv == 28
    print("PASS: registry, train/play MDP parity, candidate scope, PPO parity, K1 assets, "
          "project baseline (HW3 kicks kept, 50% speed cap), push task (baseline + trunk impulse), "
          "adaptive push task (push task + survival-gated ladder + fall penalty), "
          "DR task (push task + wider physics randomization, push held at stage 1), "
          "DR-adaptive task (adaptive task + the same DR)")
    if not args.dump:
        return
    env = load_env_cfg(BASELINE)
    print(json.dumps({"actions": normalize(env.actions),
        "scene": normalize(env.scene), "sim": normalize(env.sim),
        "decimation": env.decimation, "episode_length_s": env.episode_length_s,
        "model": {"nq": model.nq, "nv": model.nv, "nu": model.nu},
        "observations": normalize(env.observations), "rewards": normalize(env.rewards),
        "terminations": normalize(env.terminations), "events": normalize(env.events),
        "commands": normalize(env.commands), "curriculum": normalize(env.curriculum),
        "ppo": normalize(load_rl_cfg(BASELINE))}, indent=2))
