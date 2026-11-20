#!/usr/bin/env bash
# Start or continue a K1-Push-Adaptive-Flat-v0 run (readiness-based push ramp + fall penalty).
# Run from the repo root: once to start, and again whenever a job ends, until it says done.
#
#   scripts/adaptive_chain.sh <run-name> [seed] [num-envs]              # Delta: submits a job
#   LOCAL=1 scripts/adaptive_chain.sh <run-name> [seed] [num-envs]      # laptop: trains here
#
#   PARENT=<ckpt.pt>   checkpoint to start from (default checkpoints/push_s0_stage1.pt,
#                      the best fixed-ramp policy)
#   EXTRA_ITERS=<n>    iterations on top of the parent (default 10000)
#   START_LEVEL=<k>    ladder level a NEW run starts at (default 0 = 5-20 N·s; 4 = 10-30 N·s)
#   TASK, EXP          task and log folder (default the adaptive task; dr_adaptive_chain.sh sets them)
#   TRAIN_ARGS="..."   extra train CLI args, e.g. "--agent.algorithm.entropy-coef 0.001"
#
# The push level is kept in logs/rsl_rl/k1_push_adaptive/<run>.state.json, so resumes continue
# at the level the run had reached.
set -euo pipefail

RUN="${1:?Usage: scripts/adaptive_chain.sh <run-name> [seed] [num-envs]}"
SEED="${2:-0}"
ENVS="${3:-4096}"
TASK="${TASK:-K1-Push-Adaptive-Flat-v0}"
EXP="${EXP:-logs/rsl_rl/k1_push_adaptive}"
export K1_PUSH_START_LEVEL="${START_LEVEL:-0}"
PARENT="${PARENT:-checkpoints/push_s0_stage1.pt}"
EXTRA_ITERS="${EXTRA_ITERS:-10000}"
UV="uv run --no-dev"

[[ -f pyproject.toml && -d k1_push ]] || { echo "Run from the repo root." >&2; exit 1; }
mkdir -p "${EXP}"
export K1_PUSH_STATE="${EXP}/${RUN}.state.json"
TARGET_FILE="${EXP}/${RUN}.target"

best_iter=-1; best_dir=""
shopt -s nullglob
for f in "${EXP}"/*_"${RUN}"/model_*.pt; do
  n="${f##*/model_}"; n="${n%.pt}"
  if (( n > best_iter )); then best_iter=$n; best_dir="$(basename "$(dirname "$f")")"; fi
done

if (( best_iter < 0 )); then
  [[ -f "${PARENT}" ]] || { echo "Parent checkpoint not found: ${PARENT}" >&2; exit 1; }
  parent_iter=$(${UV} python scripts/checkpoint_step.py "${PARENT}" | sed -n 's/.*iter=\([0-9]*\).*/\1/p')
  [[ -n "${parent_iter}" ]] || { echo "Could not read the parent's iteration" >&2; exit 1; }
  mkdir -p "${EXP}/parent_${RUN}"
  cp "${PARENT}" "${EXP}/parent_${RUN}/model_${parent_iter}.pt"
  echo $(( parent_iter + EXTRA_ITERS )) > "${TARGET_FILE}"
  rm -f "${K1_PUSH_STATE}"  # fresh run starts at the bottom of the ladder
  load_run="parent_${RUN}"; load_ckpt="model_${parent_iter}.pt"; from_iter=${parent_iter}
  echo "New run ${RUN} from ${PARENT} (iteration ${parent_iter}), target $(cat "${TARGET_FILE}")"
else
  load_run="${best_dir}"; load_ckpt="model_${best_iter}.pt"; from_iter=${best_iter}
fi

target=$(cat "${TARGET_FILE}")
remaining=$(( target - from_iter ))
if (( remaining <= 1 )); then
  echo "Run ${RUN} is done (newest checkpoint: iteration ${from_iter})."
  [[ -f "${K1_PUSH_STATE}" ]] && echo "Push level history: ${K1_PUSH_STATE}"
  exit 0
fi

ARGS=(--env.scene.num-envs "${ENVS}" --agent.seed "${SEED}" --agent.run-name "${RUN}"
      --agent.resume True --agent.load-run "${load_run}" --agent.load-checkpoint "${load_ckpt}"
      --agent.max-iterations "${remaining}")
read -r -a EXTRA <<< "${TRAIN_ARGS:-}"
ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})
echo "${RUN}: from ${load_run}/${load_ckpt}, ${remaining} more iterations, state ${K1_PUSH_STATE}"
if [[ "${LOCAL:-0}" == "1" ]]; then
  ${UV} train "${TASK}" --log-root logs/rsl_rl "${ARGS[@]}" 2>&1 | tee -a "${EXP}/${RUN}.log"
else
  sbatch scripts/train_delta.sbatch "${TASK}" "${ARGS[@]}"
fi
