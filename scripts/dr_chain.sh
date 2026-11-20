#!/usr/bin/env bash
# Start or continue the push + DR run (K1-Push-DR-Flat-v0) on Delta, exactly like push_chain.sh:
# fine-tune from HW3's model_20999.pt, same push curriculum, held at stage 1 (10-30 N·s).
# Run from the repo root now, and again after each job ends, until it says the run is done.
#
#   scripts/dr_chain.sh <run-name> [seed] [num-envs]       e.g. scripts/dr_chain.sh dr-s0 0 4096
#
# Default end: iteration 24000 = 3,001 fine-tune iterations, the same point as stage1.
# Train longer (the push stays at 10-30 N·s): TARGET_ITER=27000 scripts/dr_chain.sh dr-s0 0 4096
set -euo pipefail
export TASK="K1-Push-DR-Flat-v0"
export EXP="logs/rsl_rl/k1_push_dr"
export TARGET_ITER="${TARGET_ITER:-24000}"
exec "$(dirname "$0")/push_chain.sh" "$@"
