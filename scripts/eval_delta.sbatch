#!/usr/bin/env bash
# Push fall-rate eval on a GPU node. Same account/partition as training, 1 h.
#
#   sbatch scripts/eval_delta.sbatch --checkpoint HW3=... --checkpoint stage0=... [more args]
#
# All arguments go to scripts/eval_push_falls.py. Results: results/push_falls.csv and the
# table at the end of logs/slurm-<jobid>.out.
#SBATCH --job-name=push-eval
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --account=CHANGE_ME
#SBATCH --partition=gpuA100x4
#SBATCH --output=logs/slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
[[ -f pyproject.toml && -d k1_push ]] || { echo "submit from the repo root" >&2; exit 1; }
echo "== $(date) job ${SLURM_JOB_ID} on $(hostname) =="
nvidia-smi || true
uv run --no-dev python scripts/eval_push_falls.py --device cuda:0 "$@"
echo "== $(date) done =="
