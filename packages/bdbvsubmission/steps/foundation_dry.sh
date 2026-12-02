#!/usr/bin/env bash
# A local dry run of the fine-tuned Chronos-2 hub track (`foundation`),
# as the submit workflow's `chronos` job runs it once `[models.foundation]`
# in packages/bdbvhub/config/hub.toml sets `submit = true`, which this
# never changes. It finds the open round on the hub, pins its inputs
# (prepare.sh), forecasts with the pinned checkpoint and runs the track
# (track.sh): the checks with the plausibility gate, then the hub
# validation on a clone of the hub. The PR body goes to
# $WORK/track-foundation/gate/pr-body.md.
# It is always a dry run: nothing is pushed and no pull request is opened.
# It reads GitHub (the hub, the checkpoint releases) and writes nothing
# there.
#
#   HASH            the checkpoint to pin (default: the round's release
#                   foundation-hub-submission-<date>, as the workflow
#                   pins it, `bdbvhub finetuned-checkpoint --round`)
#   WORK            where the outputs go (default output/foundation-dry)
#   REFERENCE_DATE  the round, a Saturday (default: the open one)
#   R_VALIDATION    false to skip hubValidations (R), as in the workflow
WORK=${WORK:-output/foundation-dry}
export WORK
# shellcheck source=packages/bdbvsubmission/steps/lib.sh
source "$(dirname "$0")/lib.sh"
export DRY_RUN=true

rm -rf "$WORK" && mkdir -p "$WORK"
export GITHUB_OUTPUT="$WORK/github-output"
export GITHUB_STEP_SUMMARY="$WORK/summary.md"

# The round, as the `detect` job finds it, with no ledger so it runs.
echo '{"schema_version": 1, "rounds": {}}' > "$WORK/state.json"
args=(detect --state "$WORK/state.json" --hub "$HUB" --force --ignore-window)
[ -n "${REFERENCE_DATE:-}" ] && args+=(--reference-date "$REFERENCE_DATE")
sci detect-new-vintage "${args[@]}" --out "$WORK/decision.json" > /dev/null
get() {
  python3 -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" \
    "$WORK/decision.json" "$1"
}
HUB_REF=$(get hub_ref) DATA_COMMIT=$(get data_commit) AS_OF=$(get as_of)
REFERENCE_DATE=$(get reference_date)
export HUB_REF DATA_COMMIT AS_OF REFERENCE_DATE

# The checkpoint, pinned for every step of the run.
BDBV_CHRONOS_FT=${HASH:-$(cli finetuned-checkpoint --round "$REFERENCE_DATE")}
export BDBV_CHRONOS_FT
echo "Round $REFERENCE_DATE, data as of $AS_OF (hub $HUB_REF)"
echo "Checkpoint: $BDBV_CHRONOS_FT"

"$(dirname "$0")/prepare.sh"

git clone --depth 1 -q "https://github.com/$HUB.git" "$WORK/hub"
TRACK_MODEL=foundation VALIDATE=true HUB_PATH="$WORK/hub" \
  R_VALIDATION=${R_VALIDATION:-true} CHECK_WINDOW=false FIT_SOURCE=fit \
  SOURCE_SHA=$(git rev-parse HEAD) "$(dirname "$0")/track.sh"
echo "Dry run: nothing was pushed. PR body:"
echo "  $WORK/track-foundation/gate/pr-body.md"
