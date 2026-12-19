#!/bin/bash
#SBATCH --job-name=bdbv-forecast-cost
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=forecast-cost-%j.log
# A diagnostic (HPC test 1): the model's forecast pass cost on this GPU,
# which SDPA kernels take the group mask, and zero-shot validation loss
# scaled by row and by place (workflow/scripts/forecast_cost.py). One
# Slurm job on one GPU, from a fresh checkout's root, with the weights
# already in HF_HOME and no network or git calls on the node:
#
#   set -a; . config/local.env; set +a
#   SBATCH_ACCOUNT=$SLURM_ACCOUNT sbatch --partition=<gpu partition> \
#     [--nodelist=<node>] workflow/scripts/forecast_cost.sh \
#     <out dir> [<held-out blocks>]
#
# The account is the site's (`SLURM_ACCOUNT` in config/local.env); sbatch
# takes it from `SBATCH_ACCOUNT`, as `#SBATCH` lines read no variables.
#
# <held-out blocks> is a run's held-out-blocks.pkl (never the test
# round's). The results are <out dir>/forecast-cost.jsonl, with the GPU's
# use while it ran in <out dir>/dmon.txt.
set -euo pipefail

OUT=$(realpath -m "$1")
VAL=${2:-}
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
mkdir -p "$OUT"
cd "$REPO"
eval "$(python3 workflow/flowlib/codestate.py env 2>/dev/null || true)"

nvidia-smi dmon -s pucm -o T > "$OUT/dmon.txt" &
dmon=$!
trap 'kill "$dmon" 2>/dev/null || true' EXIT

args=(--device cuda --size "${MODEL_SIZE:-base}")
if [ -n "$VAL" ]; then
  args+=(--val-blocks "$(realpath "$VAL")")
fi
# FORECAST_COST_ONLY: the parts to run, e.g. "ebola germany validation".
if [ -n "${FORECAST_COST_ONLY:-}" ]; then
  # shellcheck disable=SC2206
  args+=(--only $FORECAST_COST_ONLY)
fi
HF_HUB_OFFLINE=1 uv run --frozen --group chronos python \
  workflow/scripts/forecast_cost.py "${args[@]}" \
  | tee "$OUT/forecast-cost.jsonl"
