#!/bin/bash
#SBATCH --job-name=check-biases
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:15:00
#SBATCH --output=check-biases-%j.log
# An optional diagnostic: training needs none of it. It checks the
# attention biases on one GPU, on training blocks cut from simulations:
#
#   eval "$(python3 workflow/flowlib/codestate.py env)"
#   sbatch --partition=<gpu partition> --account=<account> \
#     workflow/scripts/check_biases.sh <sims dir> <adapter dir> <out dir>
#
# from the checkout's root, where git runs (flowlib.codestate).
# <sims dir> holds batches of simulations (counts-*.csv.gz, settings-*.csv),
# never the test round's: the first two give the validation outbreaks and
# the rest the training ones, at least 100. <adapter dir> is a saved
# checkpoint's `finetuned-ckpt`. Nothing is written outside <out dir>.
#
# Every part trains with the options the workflow gives the run CHECK_RUN of
# workflow/config.yaml (`finetuned`), or of its variant CHECK_VARIANT, so
# with that run's LoRA settings; only the size, batch and block limit are
# the parts' own.
#
# In order, each part under its own time limit, its result appended to
# <out>/results.jsonl as it ends (check_biases.py):
#
#   base-bias, base-none  STEPS timed steps of base with and without the
#                         biases on the same blocks, after the costliest
#                         steps' memory check, then a step of one block
#                         at the block limit, its peak memory and time
#   tiny-train            tiny with biases to 20 simulations, then resumed
#                         to 40
#   tiny-reload           its biases, and its checkpoint against its state
#   tiny-score            its checkpoint's and the base model's validation
#                         loss and forecasts, by the scoring's own command
#   saved-adapter         <adapter dir> against the group mask built whole
#
# For a trial run on a CPU: DEVICE=cpu, BIG=tiny and small STEPS,
# BIG_BATCH, BIG_LIMIT, TINY_BATCH, TINY_LIMIT, CHUNK, FIRST and SECOND.
set -euo pipefail

SIMS=$(cd "$1" && pwd)
ADAPTER=$(cd "$2" && pwd)
mkdir -p "$3"
OUT=$(cd "$3" && pwd)
DEVICE=${DEVICE:-cuda}
STEPS=${STEPS:-100}
CHECK_RUN=${CHECK_RUN:-finetuned}
CHECK_VARIANT=${CHECK_VARIANT:-}
BIG=${BIG:-base}
BIG_BATCH=${BIG_BATCH:-512}
BIG_LIMIT=${BIG_LIMIT:-2200}
TINY_BATCH=${TINY_BATCH:-1024}
TINY_LIMIT=${TINY_LIMIT:-4500}
CHUNK=${CHUNK:-100}
FIRST=${FIRST:-20}
SECOND=${SECOND:-40}
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  REPO=$SLURM_SUBMIT_DIR
else
  REPO=$(cd "$(dirname "$0")/../.." && pwd)
fi
if [ ! -f "$REPO/workflow/scripts/check_biases.sh" ]; then
  echo "submit from the checkout's root, not $REPO" >&2
  exit 1
fi
if [ -e "$OUT/results.jsonl" ]; then
  echo "$OUT holds an earlier check: give a new folder" >&2
  exit 1
fi
cd "$REPO"
state=$(python3 workflow/flowlib/codestate.py env)
eval "$state"
# Chronos-3 where the workflow's jobs read it, unless HF_HOME is given.
if [ -z "${HF_HOME:-}" ]; then
  HF_HOME=$(python3 workflow/flowlib/machine.py hf-home)
  export HF_HOME
fi
export HF_HUB_OFFLINE=1
CORES=${SLURM_CPUS_PER_TASK:-4}
limit() { if command -v timeout >/dev/null; then timeout "$@"; else "${@:2}"; fi; }

ls "$SIMS"/counts-*.csv.gz | sed 's/.*counts-\([0-9]*\).csv.gz/\1/' | sort -n \
  > "$OUT/all-seeds.txt"
first=$(sed -n 1p "$OUT/all-seeds.txt")
last=$(sed -n 2p "$OUT/all-seeds.txt")
tail -n +3 "$OUT/all-seeds.txt" > "$OUT/seeds.txt"

# train NAME LIMIT BATCH BLOCK_LIMIT CHUNK [trainer arguments]
train() {
  local name=$1 most=$2 batch=$3 block=$4 chunk=$5
  shift 5
  mkdir -p "$OUT/$name" "$OUT/store"
  echo "$(date '+%F %T') $name"
  limit "$most" uv run --no-sync --group chronos finetune-stream \
    "$SIMS" "$OUT/$name" \
    --seed-list "$OUT/seeds.txt" --validation-seeds "$first" "$last" \
    --holdout 8 --outbreaks 8000 --chunk "$chunk" \
    --blocks-per-simulation 48 --cuts 48 --draws-per-simulation 1 \
    --subset-seed 1 --univariate-share 0.2 --note "bias check" \
    --cut-workers "$((CORES - 1))" --block-store "$OUT/store" \
    --eval offload --learning-rate 1e-5 --checkpoint-above auto \
    --batch-size "$batch" --block-limit "$block" --device "$DEVICE" \
    "$@" >> "$OUT/$name/run.log" 2>&1 ||
    echo "$name stopped early: see $OUT/$name/run.log"
}

check() {
  limit 5m uv run --no-sync --group chronos python \
    workflow/scripts/check_biases.py "$OUT" --device "$DEVICE" "$@" ||
    echo "check $1 failed"
}

options() {
  uv run --no-sync python workflow/scripts/check_biases.py options \
    "$CHECK_RUN" "$CHECK_VARIANT" "$@"
}
with=$(options --size "$BIG")
without=$(options --size "$BIG" --no-biases)
small=$(options --size tiny)
printf '%s\n' "with biases: $with" "without: $without" "tiny: $small" |
  tee "$OUT/options.txt"
read -ra BIASES <<< "$with"
read -ra NONE <<< "$without"
read -ra SMALL <<< "$small"
BENCH=(--prefixes "$CHUNK" "$((2 * CHUNK))" --until "$CHUNK")
export TRAIN_BENCH_STEPS=$STEPS
train base-bias 35m "$BIG_BATCH" "$BIG_LIMIT" "$CHUNK" \
  "${BENCH[@]}" "${BIASES[@]}"
check speed base-bias
echo "$with" > "$OUT/base-bias/options.txt"
check limit base-bias "$BIG_LIMIT"
train base-none 25m "$BIG_BATCH" "$BIG_LIMIT" "$CHUNK" \
  "${BENCH[@]}" "${NONE[@]}"
check speed base-none
echo "$without" > "$OUT/base-none/options.txt"
check limit base-none "$BIG_LIMIT"
unset TRAIN_BENCH_STEPS

TINY=(--prefixes "$FIRST" "$SECOND" "${SMALL[@]}")
train tiny-train 12m "$TINY_BATCH" "$TINY_LIMIT" "$FIRST" \
  "${TINY[@]}" --until "$FIRST"
check reload tiny-train "$FIRST"
train tiny-train 12m "$TINY_BATCH" "$TINY_LIMIT" "$FIRST" \
  "${TINY[@]}" --until "$SECOND"
check resumed tiny-train "$FIRST" "$SECOND"
check score tiny-train "$SECOND"
check adapter tiny-train "$ADAPTER"
echo "$(date '+%F %T') done"
cat "$OUT/results.jsonl"
