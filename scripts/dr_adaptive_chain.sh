#!/usr/bin/env bash
# Start or continue a K1-Push-DR-Adaptive-Flat-v0 run: DR physics + the survival-gated push ladder.
# Run from the repo root once to start, and again whenever a job ends, until it says done.
#
#   PARENT=<dr checkpoint.pt> scripts/dr_adaptive_chain.sh <run-name> [seed] [num-envs]
#
# Defaults: starts at ladder level 4 (10-30 N·s, where the DR policy already survives ~97%),
# 4000 extra iterations, entropy 0.001 (the fix that kept the adaptive run's action noise down).
set -euo pipefail
export TASK="K1-Push-DR-Adaptive-Flat-v0"
export EXP="logs/rsl_rl/k1_push_dr_adaptive"
export START_LEVEL="${START_LEVEL:-4}"
export EXTRA_ITERS="${EXTRA_ITERS:-4000}"
export TRAIN_ARGS="${TRAIN_ARGS:---agent.algorithm.entropy-coef 0.001}"
: "${PARENT:?Set PARENT to the DR checkpoint to start from}"
export PARENT
exec "$(dirname "$0")/adaptive_chain.sh" "$@"
