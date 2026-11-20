"""Fall rate under ONE trunk push, for each checkpoint at each push-curriculum stage.

Same protocol as the "HW3 falls" column in PROGRESS.md: N robots walk on the play commands
(50% speed cap), each gets exactly one trunk_impulse push drawn from a TEST_STAGES impulse range
(random direction, tilt and contact point, exactly as in training), and a robot counts as
fallen if fell_over fires within --window-s after its push ends. HW3's velocity kicks are off,
so the trunk push is the only disturbance. Robots that fall before their push are excluded.

Every checkpoint sees the same seed, so the same commands and push draws at the start.

  uv run --locked --no-dev python scripts/eval_push_falls.py --device cuda:0 \
      --checkpoint HW3=logs/rsl_rl/k1_push_flat/hw3_parent/model_20999.pt \
      --checkpoint stage0=checkpoints/push_s0_stage0.pt \
      --checkpoint stage1=checkpoints/push_s0_stage1.pt \
      --checkpoint stage2=checkpoints/push_s0_stage2.pt \
      --checkpoint stage3=checkpoints/push_s0_stage3.pt

Prints a table (rows = checkpoints, columns = stages) and writes one CSV row per
(checkpoint, stage) with the fall rate overall and per push direction.
"""
import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import k1_push  # noqa: F401  (registers the tasks)
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from k1_push.push_cfgs import TEST_STAGES

TASK = "K1-Push-Flat-v0"
# Which way the force points, relative to the robot (push_direction: 0 = forward, 90 = left).
DIRECTIONS = ("fwd", "left", "back", "right")
NEVER = 1e9  # cooldown that blocks a second push


def make_env(stage, num_envs, seed, device, settle_s, task=TASK):
    cfg = load_env_cfg(task, play=True)
    cfg.curriculum.pop("push_strength", None)  # pin the stage
    cfg.events.pop("push_robot", None)  # trunk push only, no HW3 velocity kicks
    params = cfg.events["trunk_impulse"].params
    params["impulse_range"] = TEST_STAGES[stage]
    params["cooldown_s"] = settle_s  # first push lands this long after reset
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def load_policy(venv, path, device):
    agent_cfg = load_rl_cfg(TASK)
    runner = load_runner_cls(TASK)(venv, asdict(agent_cfg), device=device)
    try:
        runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
    except TypeError:  # older rsl_rl signature
        runner.load(str(path))
    return runner.get_inference_policy(device=device)


def run_trial(env, venv, policy, seed, settle_s, window_s):
    """One push per robot. Returns per-robot (pushed, fell, direction_bucket, impulse)."""
    n, dev, dt = env.num_envs, env.device, env.step_dt
    term = env.event_manager.get_term_cfg("trunk_impulse").func
    torch.manual_seed(seed)
    obs, _ = venv.reset()
    push_end = torch.full((n,), -1.0, device=dev)  # time the push ends, -1 = not pushed yet
    impulse = torch.zeros(n, device=dev)
    bucket = torch.zeros(n, dtype=torch.long, device=dev)
    resolved = torch.zeros(n, dtype=torch.bool, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    pushed = torch.zeros(n, dtype=torch.bool, device=dev)
    steps = int((settle_s[1] + 0.2 + window_s + 0.3) / dt)
    with torch.no_grad():
        for i in range(steps):
            t = (i + 1) * dt
            obs, _, dones, _ = venv.step(policy(obs))
            dones = dones.bool()
            # Falls this step: before the push -> excluded; within the window -> fell.
            pre = dones & ~resolved & ~pushed
            resolved |= pre
            hit = dones & ~resolved & pushed & (t <= push_end + window_s)
            fell |= hit
            resolved |= hit
            # Survived the whole window.
            resolved |= pushed & ~resolved & (t > push_end + window_s)
            # New pushes this step: record them, then block any further push.
            new = term._active & ~pushed & ~resolved
            if new.any():
                pushed |= new
                push_end[new] = t + term._time_remaining[new]
                impulse[new] = term.push_impulse[new]
                bucket[new] = (((term.push_direction[new] + 45.0) % 360.0) // 90.0).long()
                term._interval_time_left[new] = NEVER
    counted = pushed & resolved
    return counted.cpu(), fell.cpu(), bucket.cpu(), impulse.cpu(), int((resolved & ~pushed).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="LABEL=path/to/model.pt (repeat)")
    parser.add_argument("--stages", type=int, nargs="+", default=list(range(len(TEST_STAGES))))
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--settle-s", type=float, nargs=2, default=(2.0, 3.0),
                        help="walk this long before the push (random per robot)")
    parser.add_argument("--window-s", type=float, default=2.0, help="time after the push to count a fall")
    parser.add_argument("--out", default="results/push_falls.csv")
    parser.add_argument("--task", default=TASK,
                        help="physics to test in: K1-Push-Flat-v0 (HW3 randomization) or "
                             "K1-Push-DR-Flat-v0 (wider DR ranges)")
    args = parser.parse_args()

    checkpoints = []
    for item in args.checkpoint:
        label, _, path = item.partition("=")
        assert path and Path(path).is_file(), f"bad --checkpoint {item!r} (want LABEL=existing.pt)"
        checkpoints.append((label, path))

    rows, table = [], {}
    for stage in args.stages:
        env = make_env(stage, args.num_envs, args.seed, args.device, tuple(args.settle_s), args.task)
        venv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
        lo, hi = TEST_STAGES[stage]
        for label, path in checkpoints:
            policy = load_policy(venv, path, args.device)
            counted, fell, bucket, impulse, pre = run_trial(
                env, venv, policy, args.seed, tuple(args.settle_s), args.window_s)
            n, f = int(counted.sum()), int((fell & counted).sum())
            row = {"checkpoint": label, "path": path, "stage": stage, "impulse_lo": lo,
                   "impulse_hi": hi, "pushed": n, "falls": f,
                   "fall_rate": round(f / max(n, 1), 4), "fell_before_push": pre,
                   "mean_impulse": round(float(impulse[counted].mean()) if n else 0.0, 2)}
            for k, name in enumerate(DIRECTIONS):
                m = counted & (bucket == k)
                row[f"fall_rate_{name}"] = round(int((fell & m).sum()) / max(int(m.sum()), 1), 4)
            rows.append(row)
            table[(label, stage)] = f"{100 * f / max(n, 1):.0f}% ({f}/{n})"
            print(f"stage {stage} ({lo:g}-{hi:g} N·s)  {label:>10}: {table[(label, stage)]}"
                  f"  [fell before push: {pre}]", flush=True)
        env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    header = "| Checkpoint | " + " | ".join(
        f"Stage {s} ({TEST_STAGES[s][0]:g}–{TEST_STAGES[s][1]:g} N·s)"
        for s in args.stages) + " |"
    print("\nFalls from one trunk push\n")
    print(header)
    print("|---" * (len(args.stages) + 1) + "|")
    for label, _ in checkpoints:
        print(f"| {label} | " + " | ".join(table[(label, s)] for s in args.stages) + " |")
    print(f"\nCSV (with per-direction rates): {out}")


if __name__ == "__main__":
    main()
