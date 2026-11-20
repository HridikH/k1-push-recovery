"""Pick one checkpoint per test level out of a push run and copy them to checkpoints/.

A push run is a chain of jobs, each in its own folder logs/rsl_rl/k1_push_flat/<time>_<run>.
This reads every checkpoint's common_step_counter, works out the training impulse range it was
at (steps counted from PUSH_PARENT_STEP, exactly like the curriculum), and for each of the 4
TEST_STAGES copies the LAST checkpoint whose training pushes were no harder than that test
level (training upper bound <= test upper bound) to checkpoints/<prefix>_stage<k>.pt.

  uv run --locked --no-dev python scripts/stage_checkpoints.py push-s0 --prefix push_s0

For a K1-Push-Adaptive-Flat-v0 run, pass its state file instead; the training level of each
checkpoint then comes from the level history the curriculum saved:

  uv run --locked --no-dev python scripts/stage_checkpoints.py adapt-s0 --prefix adapt_s0 \
      --experiment-dir logs/rsl_rl/k1_push_adaptive --state logs/rsl_rl/k1_push_adaptive/adapt-s0.state.json
"""
import json
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from k1_push.push_cfgs import ITERATION, PUSH_IMPULSE_STAGES, PUSH_PARENT_STEP, TEST_STAGES


def training_range(steps):
    return [r for start, r in PUSH_IMPULSE_STAGES if steps >= start][-1]


def adaptive_range(state):
    """Training impulse range at an absolute step counter, from the adaptive level history."""
    ladder = [tuple(r) for r in state["ladder"]]
    changes = sorted((h[0], h[2]) for h in state["history"])
    start = state["history"][0][1] if state["history"] else state["level"]

    def at(counter):
        level = start
        for step, new_level in changes:
            if step <= counter:
                level = new_level
        return ladder[level]
    return at


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_name", help="the --agent.run-name used for the push run")
    parser.add_argument("--prefix", default=None, help="output name prefix (default: run name)")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--experiment-dir", default="logs/rsl_rl/k1_push_flat")
    parser.add_argument("--state", default=None, help="adaptive run: its <run>.state.json")
    parser.add_argument("--max-stage", type=int, default=len(TEST_STAGES) - 1,
                        help="last test level to pick (DR run, push held at stage 1: --max-stage 1)")
    args = parser.parse_args()
    adaptive = adaptive_range(json.loads(Path(args.state).read_text())) if args.state else None

    paths = sorted(Path(args.experiment_dir).glob(f"*_{args.run_name}/model_*.pt"))
    assert paths, f"no checkpoints in {args.experiment_dir}/*_{args.run_name}/"
    ckpts = []  # (steps, iter, training range, path)
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        counter = ((ckpt.get("infos") or {}).get("env_state") or {}).get("common_step_counter")
        if counter is None or counter < PUSH_PARENT_STEP:
            continue
        steps = counter - PUSH_PARENT_STEP
        trained = adaptive(counter) if adaptive else training_range(steps)
        ckpts.append((steps, ckpt.get("iter"), trained, path))
    assert ckpts, "no checkpoints with a step counter past the parent"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or args.run_name
    final_hi = PUSH_IMPULSE_STAGES[-1][1][1]
    print(f"\n{'stage':>5} {'test (N·s)':>12} {'trained at':>12} {'iter':>7} {'fine-tune iters':>16}  source")
    for k, test in enumerate(TEST_STAGES[:args.max_stage + 1]):
        eligible = [c for c in ckpts if c[2][1] <= test[1]]
        reached = any(c[2][1] >= test[1] for c in ckpts) or test[1] > final_hi
        if not eligible or not reached:
            print(f"{k:>5} {str(test):>12}  MISSING: the run hasn't trained up to this level yet")
            continue
        steps, it, trained, path = max(eligible, key=lambda c: c[0])
        dest = out / f"{prefix}_stage{k}.pt"
        shutil.copy2(path, dest)
        print(f"{k:>5} {str(test):>12} {str(tuple(trained)):>12} {it:>7} {steps // ITERATION:>16}  {path} -> {dest}")


if __name__ == "__main__":
    main()
