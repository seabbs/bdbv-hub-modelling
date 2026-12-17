#!/bin/bash
#SBATCH --job-name=bdbv-bench-trainer
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=bench-trainer-%j.log
# An optional diagnostic: training needs none of it. It times the
# fine-tuning trainer's steps on this machine's GPU, one option at a time:
# steps a minute, series a second, peak GPU memory and the GPU's use,
# clocks and power while it trains (nvidia-smi dmon). One Slurm job, on one GPU:
#
#   eval "$(python3 workflow/flowlib/codestate.py env)"
#   sbatch --partition=<gpu partition> --account=<account> --gres=gpu:1 \
#     workflow/scripts/bench_trainer.sh <round sims dir> <out dir>
#
# from the checkout's root, where git runs: the eval sets the code state
# and sbatch passes it on, so the GPU node needs no git. On a workstation
# it runs as a plain script. <round sims dir> is a round's
# simulations (<ROOT>/rounds/r<N>/sims, never the test round's): its first
# five batches give the validation outbreaks and the rest one chunk of
# training outbreaks. The first option cuts the chunk into <out>/store,
# which the others load. Each option trains BENCH_STEPS steps (default
# 150) from base Chronos-3 after a warm-up (TRAIN_BENCH_STEPS), as the
# workflow's trainer runs them, and writes <out>/<option>/bench.json.
# The table is <out>/summary.tsv. Training checkpoints are never written.
#
# OPTIONS (space separated) picks the options; each is NAME, with the
# environment and trainer arguments of `option` below. `kernels` profiles
# a few steps (TRAIN_PROFILE_STEPS), and the table counts the
# scaled-dot-product attention kernels its trace ran with gradients.
# SIZE is the Chronos-3 size trained (default base).
#
# The `cpu<N>` options train on N of the job's cores (taskset), torch's
# threads as many, and profile CPU_PROFILE steps (default 10, 0 none); `cpu<N>prefetch` builds each
# step's batch while the step before it runs (TRAIN_PREFETCH). None cuts
# the next chunk while it trains (--outbreaks 100), so their steps run
# beside no cutting. Ask sbatch for the most cores any option takes
# (--cpus-per-task). WORKERS is the trainer's cutting workers (default
# the job's cores less one). The table's `series_per_s_unprofiled` is
# the rate over the timed steps after the profile, and `build_ms` the
# mean time a step waited for its batches.
set -euo pipefail

SIMS=$(realpath "$1")
OUT=$(realpath -m "$2")
STEPS=${BENCH_STEPS:-150}
OPTIONS=${OPTIONS:-reference emptycache batch1024 batch4096 limit2000}
# Under sbatch the script runs from Slurm's copy of it, so the checkout is
# the folder it was submitted from (the checkout's root, as above).
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  REPO=$SLURM_SUBMIT_DIR
else
  REPO=$(cd "$(dirname "$0")/../.." && pwd)
fi
if [ ! -f "$REPO/workflow/scripts/bench_trainer.sh" ]; then
  echo "submit from the checkout's root, not $REPO" >&2
  exit 1
fi
# The code state the trainer records, as workflow jobs get it: passed by
# sbatch from where it was submitted, else read with git here, else stop
# (flowlib.codestate), so a GPU node without git runs it.
state=$(python3 "$REPO/workflow/flowlib/codestate.py" env)
eval "$state"
mkdir -p "$OUT/sims" "$OUT/store"

# The round's batches, linked so nothing is written beside them.
for f in "$SIMS"/counts-*.csv.gz "$SIMS"/settings-*.csv; do
  ln -sf "$f" "$OUT/sims/"
done
ls "$SIMS"/counts-*.csv.gz | sed 's/.*counts-\([0-9]*\).csv.gz/\1/' | sort -n \
  > "$OUT/all-seeds.txt"
held=$(head -5 "$OUT/all-seeds.txt")
tail -n +6 "$OUT/all-seeds.txt" > "$OUT/seeds.txt"
first=$(echo "$held" | head -1)
last=$(echo "$held" | tail -1)
workers=${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-$(nproc)} - 1 ))}

# option NAME: the environment and the trainer's arguments of an option.
option() {
  case $1 in
    reference) echo "" ;;
    emptycache) echo "TRAIN_EMPTY_CACHE_EVERY=1 --" ;;
    kernels) echo "TRAIN_PROFILE_STEPS=5 --" ;;
    cpu*prefetch)
      local n=${1#cpu}
      echo "CORES=${n%prefetch} TRAIN_PROFILE_STEPS=${CPU_PROFILE:-10} TRAIN_PREFETCH=1" \
        "-- --outbreaks 100"
      ;;
    cpu*)
      echo "CORES=${1#cpu} TRAIN_PROFILE_STEPS=${CPU_PROFILE:-10}" \
        "-- --outbreaks 100"
      ;;
    batch1024) echo "-- --batch-size 1024" ;;
    batch4096) echo "-- --batch-size 4096" ;;
    limit2000) echo "-- --block-limit 2000" ;;
    *) echo "unknown option $1" >&2; return 1 ;;
  esac
}

run() {
  local name=$1 envs=() args=() seen=0 pin=()
  for word in $(option "$name"); do
    if [ "$word" = "--" ]; then seen=1
    elif [ $seen = 0 ]; then envs+=("$word")
    else args+=("$word"); fi
  done
  # CORES=N: the trainer runs on the first N of the job's cores.
  for word in "${envs[@]}"; do
    if [ "${word%%=*}" = CORES ]; then
      pin=(taskset -c "$(python3 -c "import os
print(','.join(map(str, sorted(os.sched_getaffinity(0))[:${word#*=}])))")")
    fi
  done
  mkdir -p "$OUT/$name"
  # The option's environment, which the table reads.
  printf '%s\n' "${envs[@]}" > "$OUT/$name/option.txt"
  nvidia-smi dmon -s pucm -o T > "$OUT/$name/dmon.txt" &
  local dmon=$!
  (
    cd "$REPO"
    "${pin[@]}" env TRAIN_BENCH_STEPS="$STEPS" \
      HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
      "${envs[@]}" uv run --group chronos finetune-stream \
      "$OUT/sims" "$OUT/$name" \
      --seed-list "$OUT/seeds.txt" --validation-seeds "$first" "$last" \
      --holdout 4 --outbreaks 8000 --prefixes 100 200 --chunk 100 \
      --blocks-per-simulation 48 --cuts 48 --draws-per-simulation 1 \
      --subset-seed 1 --univariate-share 0.2 --note bench \
      --cut-workers "$workers" --block-store "$OUT/store" --eval offload \
      --quiet-min-cases 10 --series-bias --bias-lr 1e-3 \
      --learning-rate 1e-5 --precision auto --checkpoint-above auto \
      --batch-size 256 --block-limit auto --device "${DEVICE:-cuda}" \
      --size "${SIZE:-base}" \
      --release-layer packages/nowcastfoundation/config/finetune/release-layer.yaml \
      --until 100 "${args[@]}"
  ) > "$OUT/$name/run.log" 2>&1 || echo "$name failed: see $OUT/$name/run.log"
  kill "$dmon" 2>/dev/null || true
}

for name in $OPTIONS; do
  run "$name"
done

# One row an option: its rate, memory and the GPU's use while it trained.
uv run --project "$REPO" python - "$OUT" $OPTIONS <<'EOF'
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

out, names = Path(sys.argv[1]), sys.argv[2:]
rows = []

for name in names:
    bench = out / name / "bench.json"
    if not bench.exists():
        rows.append({"option": name, "steps_per_min": "failed"})
        continue
    b = json.loads(bench.read_text())
    memory = pd.read_csv(out / name / "memory.csv")
    dmon = pd.read_csv(
        out / name / "dmon.txt", comment="#", sep=r"\s+", header=None
    )
    busy = dmon[dmon[5] > 0]
    # The attention kernels the profiled steps ran (`kernels`).
    kernels = Counter()
    for trace in (out / name / "profile").glob("*-trace.json"):
        for event in json.loads(trace.read_text()).get("traceEvents", []):
            kind = str(event.get("name", ""))
            if kind.startswith("aten::_scaled_dot_product_"):
                kernels[kind.removeprefix("aten::_scaled_dot_product_")] += 1
    batch = next(
        (
            line.split("batch ")[1].split(" series")[0]
            for line in (out / name / "run.log").read_text().splitlines()
            if "[train] batch " in line
        ),
        "",
    )
    # The timed steps after any profile, and each one's wait for batches.
    profiled = next(
        (
            int(w.split("=")[1])
            for w in (out / name / "option.txt").read_text().split()
            if w.startswith("TRAIN_PROFILE_STEPS=")
        ),
        0,
    )
    first = b["warmup"] + (profiled + 1 if profiled else 0)
    seconds = b.get("step_seconds", [])[first:]
    builds = b.get("build_seconds", [])[b["warmup"] :]
    device = next(
        (
            line
            for line in (out / name / "run.log").read_text().splitlines()
            if "[train] device " in line
        ),
        "",
    )
    cores = re.search(r"(\d+) CPU cores", device)
    threads = re.search(r"(\d+) torch threads", device)
    rows.append(
        {
            "option": name,
            "batch": batch,
            "cores": cores[1] if cores else "",
            "torch_threads": threads[1] if threads else "",
            "steps_per_min": round(b["steps_per_min"], 1),
            "series_per_s": round(b["series_per_s"]),
            "series_per_s_unprofiled": (
                round(sum(b["series"][first:]) / sum(seconds))
                if seconds
                else ""
            ),
            "build_ms": (
                round(1e3 * sum(builds) / len(builds), 1) if builds else ""
            ),
            "peak_gb": round(memory["measured"].max() / 1e9, 2),
            "recomputed": round(memory["recomputed"].mean(), 3),
            "sm_pct": round(busy[5].mean()),
            "power_w": round(busy[2].mean()),
            "mean_loss": round(sum(b["losses"]) / len(b["losses"]), 4),
            "sdpa_kernels": " ".join(f"{k}:{n}" for k, n in kernels.items()),
        }
    )
table = pd.DataFrame(rows)
table.to_csv(out / "summary.tsv", sep="\t", index=False)
print(table.to_string(index=False))
EOF
