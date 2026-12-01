#!/usr/bin/env bash
# Walk the fallback chain over the candidates in $WORK/candidates and
# write $WORK/gate (provenance and the selected candidate).
#
#   VALIDATE=true|false  run the hub validation hook (default true)
#   NO_SHADOWS=true      leave the shadow candidates out (track.sh)
#   ONLY_MODEL=true      submit $MODEL or nothing, never another candidate
#                        in its place (track.sh)
# Exits 3 when every candidate is ruled out and the round is skipped.
# shellcheck source=packages/bdbvsubmission/steps/lib.sh
source "$(dirname "$0")/lib.sh"

args=(--policy "$POLICY" --candidates "$WORK/candidates" --model "$MODEL"
  --out "$WORK/gate")
if [ -f "$WORK/inputs/tasks.json" ]; then
  args+=(--tasks "$WORK/inputs/tasks.json")
fi
if [ "${NO_SHADOWS:-false}" = "true" ]; then
  args+=(--no-shadows)
fi
if [ "${ONLY_MODEL:-false}" = "true" ]; then
  args+=(--only-model)
fi
if [ "${VALIDATE:-true}" = "true" ]; then
  args+=(--validate-cmd "$CI_DIR/steps/validate_hub.sh {submission}")
fi
status=0
progress "selection and hub validation started"
sci python -m bdbvsubmission.select_candidate "${args[@]}" || status=$?
progress "selection and hub validation done (exit $status)"
# Each validated candidate's hub-validation.log, printed and kept in the
# gate artefact (gate/validation/<id>.log), so a validation failure says
# which check failed.
mkdir -p "$WORK/gate/validation"
for log in "$WORK"/candidates/*/hub-validation.log; do
  [ -f "$log" ] || continue
  id=$(basename "$(dirname "$log")")
  cp "$log" "$WORK/gate/validation/$id.log"
  echo "::group::hub validation: $id"
  cat "$log"
  echo "::endgroup::"
done
if [ "$status" = 0 ]; then
  # The selected file becomes the file the PR holds. A resubmission keeps
  # the hub's rows unchanged and adds this forecast's.
  : "${REFERENCE_DATE:?}"
  for f in $(find "$WORK/gate/selected/submission" -name '*.csv' | sort); do
    append_previous "$f"
  done
  # The reported counts, for the PR body's summary against recent weeks.
  cp "$WORK/inputs/time-series.csv" "$WORK/gate/time-series.csv"
  # The weekly R_t plot for the PR body, when the file has wk R_t rows.
  sub=$(find "$WORK/gate/selected/submission" -name '*.csv' | sort | head -n 1)
  if [ -n "$sub" ] && grep -q ',wk R_t,' "$sub"; then
    cli plot-rt-submission --submission "$sub" \
      --names "$WORK/gate/time-series.csv" \
      --out "$WORK/gate/selected/rt.png" \
      || echo "::warning::the R_t plot failed"
  fi
fi
exit "$status"
