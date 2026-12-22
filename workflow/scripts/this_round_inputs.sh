#!/usr/bin/env bash
# The inputs of the this-round page (`this_round`, rules/report.smk):
# the latest Submit run on main's artefacts, the fit store, and every
# candidate's hub table for the run's round (`fit-store archive`), and
# every hub team's submitted files.
#
#   this_round_inputs.sh OUT_DIR DATA_DIR RUN_FILE
#
# RUN_FILE holds the run id first (workflow/scripts/hub_watch.sh writes
# it). Writes OUT_DIR/run/ (the run's `inputs`, `gate` and
# `baseline-gate` artefacts, the renewal gate's pick's `candidate-<id>`
# artefact under candidates/<id>/ and run.json), OUT_DIR/store/,
# OUT_DIR/chronos.env and OUT_DIR/candidates.csv.gz. A model with no good
# stored fit at the round's origin, such as a failed Chronos-3 fit, is
# left out. `foundation` is the forecast the submission picks
# (packages/bdbvsubmission/steps/pin_finetuned.sh): the base forecast in
# the round's release, else the small checkpoint's. chronos.env holds the
# size and checkpoint it was picked at.
set -eu
out=$1 data=$2 run_file=$3
repo=${REPO:-seabbs/bdbv-hub-modelling}
models=(renewalbvd renewalsp renewal randomwalknowcast randomwalk
  foundation_zeroshot)
run=$(awk '{print $1; exit}' "$run_file")
rm -rf "$out/run" && mkdir -p "$out/run"
for name in inputs gate baseline-gate; do
  gh run download "$run" -R "$repo" -n "$name" -D "$out/run/$name" ||
    echo "no $name artefact in run $run yet"
done
# The renewal gate's pick, or its first candidate when the round was
# skipped: its checks and hub file, for the warned-location plot.
pick=$(python3 -c 'import json, sys
from pathlib import Path
found = sorted(Path(sys.argv[1]).glob("**/provenance.json"))
p = json.loads(found[0].read_text()) if found else {}
print(p.get("selected") or (p.get("attempts") or [{}])[0].get("id", ""))' \
  "$out/run/gate")
if [ -n "$pick" ]; then
  gh run download "$run" -R "$repo" -n "candidate-$pick" \
    -D "$out/run/candidates/$pick" ||
    echo "no candidate-$pick artefact in run $run"
fi
gh run view "$run" -R "$repo" --json databaseId,headSha,status,conclusion \
  --jq '{run: .databaseId, sha: .headSha, mode: (.status + " " + .conclusion)}' \
  > "$out/run/run.json"
ctx="$out/run/inputs/inputs/context.json"
origin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["as_of"])' "$ctx")
ref=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["reference_date"])' "$ctx")
rm -rf "$out/store"
uv run fit-store-artifact fetch "$out/store"
export BDBV_DATA_DIR=$data
# Archive the hub tables of the models after $1, the file.
archive() {
  local file=$1
  shift
  uv run bdbvhub fit-store archive --store "$out/store" \
    --data "$data" --origin "$origin" --reference-date "$ref" \
    --models "$@" --out "$file" ||
    echo "not every one of $* has a forecast at $origin"
}
archive "$out/candidates.csv.gz" "${models[@]}"
# The base forecast is added to the fetched store only.
rm -f "$out/chronos.env" "$out/foundation.csv.gz"
if STORE=$out/store AS_OF=$origin REFERENCE_DATE=$ref SIZE='' \
  GITHUB_ENV=$out/chronos.env \
  bash packages/bdbvsubmission/steps/pin_finetuned.sh; then
  (
    set -a
    # shellcheck disable=SC1091
    . "$out/chronos.env"
    archive "$out/foundation.csv.gz" foundation
  )
else
  echo "no fine-tuned checkpoint for $ref"
fi
if [ -s "$out/foundation.csv.gz" ]; then
  { gzip -dc "$out/candidates.csv.gz"
    gzip -dc "$out/foundation.csv.gz" | tail -n +2; } |
    gzip > "$out/candidates.tmp"
  mv "$out/candidates.tmp" "$out/candidates.csv.gz"
  rm "$out/foundation.csv.gz"
fi
test -s "$out/candidates.csv.gz"
# Every hub team's files (read-only from the hub repo), for the round's
# submissions beside ours: openly licensed ones in hub/, others in
# hub-raw/ (`bdbvhub.compare.fetch_hub_submissions`).
rm -rf "$out/hub" "$out/hub-raw"
uv run python -c 'import sys
from bdbvhub.compare import fetch_hub_submissions
fetch_hub_submissions(sys.argv[1], sys.argv[2])' "$out/hub" "$out/hub-raw"
