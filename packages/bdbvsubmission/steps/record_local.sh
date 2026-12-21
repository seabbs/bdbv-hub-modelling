#!/usr/bin/env bash
# Record on the ledger branch a hub model submitted outside CI, such as a
# forecast made locally with the same pipeline (submit.sh run by hand),
# so the round's release lists it. The model's record says submitted,
# with its hub pull request, the commit it was made from and no run, and
# its gate's small files are archived at archive/<round>/local/<model>.
# Only a pull request that was opened or updated is recorded. A run in CI
# that could not submit the model leaves this record as it is
# (`detect_new_vintage.record_model`). submit.sh calls it after a live
# submission outside GitHub Actions.
#
#   record_local.sh [OUTCOME]
#
#   OUTCOME         open-or-update-pr's outcome JSON
#                   (default $WORK/gate/pr-outcome.json)
#   MODEL_ID, REFERENCE_DATE
#   SOURCE_SHA      the commit the forecast was made from (default HEAD)
#   LEDGER_BRANCH   default submission-ledger
# shellcheck source=packages/bdbvsubmission/steps/lib.sh
source "$(dirname "$0")/lib.sh"

: "${MODEL_ID:?}" "${REFERENCE_DATE:?}"
gate="$WORK/gate"
outcome=${1:-$gate/pr-outcome.json}
read -r action pr_url < <(python3 -c 'import json, sys
o = json.load(open(sys.argv[1]))
print(o.get("action", ""), o.get("pr_url", ""))' "$outcome")
case "$action" in
  created | updated) ;;
  *)
    note "Ledger: $MODEL_ID for $REFERENCE_DATE not recorded ($action)."
    exit 0
    ;;
esac
produced_by=$(python3 -c 'import json, sys
print(json.load(open(sys.argv[1])).get("produced_by", ""))' \
  "$gate/provenance.json" 2> /dev/null || true)
commit=${SOURCE_SHA:-$(git rev-parse HEAD)}
ledger="$WORK/ledger"
ledger_worktree "$ledger"
rel="archive/$REFERENCE_DATE/local/$MODEL_ID"

write_record() {
  sci detect-new-vintage record-model --state "$ledger/state.json" \
    --reference-date "$REFERENCE_DATE" --model-id "$MODEL_ID" \
    --status submitted --pr-url "$pr_url" --produced-by "$produced_by" \
    --run "" --code-commit "$commit" --archive "$rel"
  archive_gate "$gate" "$ledger/$rel"
  submissions_table "$ledger"
}

ledger_push "$ledger" \
  "Record $REFERENCE_DATE: $MODEL_ID submitted outside CI" write_record
note "Ledger: $MODEL_ID for $REFERENCE_DATE recorded as submitted ($pr_url)."
