#!/usr/bin/env bash
# Submit the next 4 h job of a push run. Run it from the repo root, once now and again after
# each job finishes, until it says the run is done.
#
#   scripts/push_chain.sh <run-name> [seed] [num-envs]
#   e.g. scripts/push_chain.sh push-s0 0 4096
#
# First call: fine-tunes K1-Push-Flat-v0 from HW3's model_20999.pt (the parent PUSH_PARENT_STEP
# is set for). Later calls: resume from the run's newest checkpoint, so the push curriculum
# continues where it stopped. The run ends at iteration TARGET_ITER = parent + 9001:
# stage 0 for 1000 iterations, stage 1 for 2000, stage 2 for 3000, stage 3 for 3000.
set -euo pipefail

RUN="${1:?Usage: scripts/push_chain.sh <run-name> [seed] [num-envs]}"
SEED="${2:-0}"
ENVS="${3:-4096}"
TASK="${TASK:-K1-Push-Flat-v0}"
EXP="${EXP:-logs/rsl_rl/k1_push_flat}"
PARENT_DIR="${EXP}/hw3_parent"
PARENT_CKPT="model_20999.pt"
PARENT_ITER=20999
TARGET_ITER="${TARGET_ITER:-30000}"

[[ -f pyproject.toml && -d k1_push ]] || { echo "Run from the repo root." >&2; exit 1; }

# Newest checkpoint across every job folder of this run.
best_iter=-1; best_dir=""
shopt -s nullglob
for f in "${EXP}"/*_"${RUN}"/model_*.pt; do
  n="${f##*/model_}"; n="${n%.pt}"
  if (( n > best_iter )); then best_iter=$n; best_dir="$(basename "$(dirname "$f")")"; fi
done

if (( best_iter < 0 )); then
  # First job: start from the HW3 parent.
  if [[ ! -f "${PARENT_DIR}/${PARENT_CKPT}" && -f "logs/rsl_rl/k1_push_flat/hw3_parent/${PARENT_CKPT}" ]]; then
    mkdir -p "${PARENT_DIR}"
    cp "logs/rsl_rl/k1_push_flat/hw3_parent/${PARENT_CKPT}" "${PARENT_DIR}/"
  fi
  if [[ ! -f "${PARENT_DIR}/${PARENT_CKPT}" ]]; then
    mkdir -p "${PARENT_DIR}"
    git show "origin/recovery_rewards:checkpoints/${PARENT_CKPT}" > "${PARENT_DIR}/${PARENT_CKPT}"
    echo "Copied HW3 parent to ${PARENT_DIR}/${PARENT_CKPT}"
  fi
  load_run="hw3_parent"; load_ckpt="${PARENT_CKPT}"; from_iter=${PARENT_ITER}
else
  load_run="${best_dir}"; load_ckpt="model_${best_iter}.pt"; from_iter=${best_iter}
fi

remaining=$(( TARGET_ITER - from_iter ))
if (( remaining <= 1 )); then
  echo "Run ${RUN} is done (newest checkpoint: iteration ${from_iter})."
  echo "Next: uv run --no-dev python scripts/stage_checkpoints.py ${RUN} --prefix ${RUN} --experiment-dir ${EXP}"
  exit 0
fi

echo "Submitting ${RUN}: from ${load_run}/${load_ckpt} (iter ${from_iter}), ${remaining} more iterations"
sbatch scripts/train_delta.sbatch "${TASK}" \
  --env.scene.num-envs "${ENVS}" \
  --agent.seed "${SEED}" \
  --agent.run-name "${RUN}" \
  --agent.resume True \
  --agent.load-run "${load_run}" \
  --agent.load-checkpoint "${load_ckpt}" \
  --agent.max-iterations "${remaining}"
