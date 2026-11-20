"""Trunk impulse and push curriculum in a short CPU/GPU sim: impulse, tilt, contact point, stages."""
import argparse
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import k1_push  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from k1_push.mdp.events import PUSH_LOGS
from k1_push.push_cfgs import PUSH_IMPULSE_STAGES

TASK = "K1-Push-Flat-v0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 8
    cfg.seed = 0
    cfg.events["trunk_impulse"].params["cooldown_s"] = (0.02, 0.06)  # push often, for the test
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        env.reset()
        impulse = env.event_manager.get_term_cfg("trunk_impulse")
        term, (trunk,) = impulse.func, impulse.params["asset_cfg"].body_ids
        robot = env.scene["robot"]
        p = impulse.params
        max_tilt = math.radians(max(abs(t) for t in p["tilt_deg"]))
        (j_lo, j_hi), (d_lo, d_hi) = p["impulse_range"], p["duration_s"]
        pushes, ended = 0, 0
        zero = torch.zeros((8, 22), device=args.device)  # hold the default pose
        for _ in range(100):
            was_active = term._active.clone()
            env.step(zero)
            wrench = robot.data.body_external_wrench  # (envs, bodies, 6): force, torque; a fresh copy
            force, torque = wrench[:, trunk, :3], wrench[:, trunk, 3:]
            on = term._active
            size = force.norm(dim=-1)  # length of each force arrow
            J = term.push_impulse[on]
            assert ((J >= j_lo - 1e-4) & (J <= j_hi + 1e-4)).all(), J
            assert ((size[on] >= J / d_hi - 1e-2) & (size[on] <= J / d_lo + 1e-2)).all(), "force != J / duration"
            assert torch.allclose(term.push_size[on], size[on], atol=1e-2), "push_size != applied force"
            tilt = torch.asin(force[on, 2] / size[on])  # angle above/below level
            assert (tilt.abs() <= max_tilt + 1e-4).all()
            # Contact point: torque = offset × force, offset matches the logged height/side.
            offset = term._contact_w[on]
            torch.testing.assert_close(torque[on], torch.cross(offset, force[on], dim=-1), atol=1e-2, rtol=1e-4)
            torch.testing.assert_close(offset[:, 2] * 100, term.push_height[on], atol=1e-3, rtol=0)
            torch.testing.assert_close(offset[:, :2].norm(dim=-1) * 100, term.push_side[on].abs(), atol=1e-3, rtol=0)
            assert ((term.push_height[on] >= 0) & (term.push_height[on] <= p["height_range"][1] * 100 + 1e-3)).all()
            assert (term.push_side[on].abs() <= max(map(abs, p["lateral_range"])) * 100 + 1e-3).all()
            assert torch.count_nonzero(wrench[~on, trunk]) == 0, "inactive env still pushed"
            pushes += int((on & ~was_active).sum())  # envs whose push started this step
            ended += int((was_active & ~on).sum())
        assert pushes > 8 and ended > 8, (pushes, ended)
        assert ((term.push_size > 0) == term._active).all(), "push_size metric out of sync"
        env.metrics_manager.compute()
        live = dict(env.metrics_manager.get_active_iterable_terms(0))
        for name in PUSH_LOGS:  # each viser plot reads the live push
            torch.testing.assert_close(live[name][0], getattr(term, name)[0].item())

        # Curriculum: stages follow steps since start_step, and fill the event's impulse_range.
        curriculum = env.curriculum_manager
        term_cfg = curriculum._term_cfgs[curriculum._term_names.index("push_strength")]
        term_cfg.params["start_step"] = 10_000_000  # pretend we fine-tuned from a long run
        for stage, (step, impulse_range) in enumerate(PUSH_IMPULSE_STAGES):
            env.common_step_counter = 10_000_000 + step
            curriculum.compute()
            assert curriculum._curriculum_state["push_strength"]["stage"] == stage
            assert impulse.params["impulse_range"] == impulse_range
            env.metrics_manager.compute()
            assert dict(env.metrics_manager.get_active_iterable_terms(0))["push_stage"][0] == stage
        env.reset()
        wrench = robot.data.body_external_wrench
        assert torch.count_nonzero(wrench[:, trunk]) == 0 and not term._active.any(), "reset left a push on"
        assert all(torch.count_nonzero(getattr(term, name)) == 0 for name in PUSH_LOGS), "reset left push logs"
        print(f"PASS: {TASK}, {pushes} pushes in 100 steps: impulse/force/tilt in range, torque matches "
              f"the contact point, metrics match, {len(PUSH_IMPULSE_STAGES)} curriculum stages, reset clears")
    finally:
        env.close()


if __name__ == "__main__":
    main()
