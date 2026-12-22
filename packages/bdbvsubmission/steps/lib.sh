# shellcheck shell=bash
# Shared settings for the step scripts. Sourced, not run.
#
# The workflow and run_dry.sh call the same steps, so the dry run
# exercises the workflow's logic rather than a copy of it.
#
#   CI_DIR         this packages/bdbvsubmission/ directory (the submission-ci uv project)
#   WORK           where every output of the run goes (default output/ci)
#   FORECAST_CLI   the main repo's CLI (default `uv run bdbvhub`)
#   MODEL          main repo model name (default: `[submission] model` in
#                  packages/bdbvhub/config/hub.toml)
#   MODEL_ID       hub model id (default: packages/bdbvhub/config/hub.toml,
#                  `bdbvhub hub-id`)

set -euo pipefail

CI_DIR=${CI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-output/ci}
FORECAST_CLI=${FORECAST_CLI:-uv run bdbvhub}
MODEL=${MODEL:-}
# The main repo's CLI reads and writes the tidy data here, so the data
# the prepare job pins travel with the `inputs` artefact.
export BDBV_DATA_DIR=${BDBV_DATA_DIR:-$WORK/inputs/data}
export BDBV_RAW_DIR=${BDBV_RAW_DIR:-$WORK/raw}
MODEL_ID=${MODEL_ID:-}
POLICY=${POLICY:-$CI_DIR/policy.toml}
HUB=${HUB:-InsightNet-US/BDBV-Modeling-Hub}

# The submission-ci tools, run from their own small environment.
sci() {
  uv run --quiet --project "$CI_DIR" "$@"
}

# The main repo's fit store artifacts (bdbvhub.store.artifact): standard
# library and gh only, so it runs without the forecast environment.
fit_store() {
  python3 -I "$CI_DIR/../../packages/bdbvhub/src/bdbvhub/store/artifact.py" "$@"
}

# Run the main repo's CLI (word-split on purpose), outside the
# submission-ci environment that `sci` may have activated.
cli() {
  # shellcheck disable=SC2086
  env -u VIRTUAL_ENV $FORECAST_CLI "$@"
}

# Add the HPC's base forecast of a round to the fetched store $1, from the
# round's checkpoint release (bdbvhub.store.round_forecast). $2 is
# <origin>=<release>. It says what it found, and any failure leaves the
# store as it is. ROUND_FORECAST_CLI replaces the command in the tests.
round_forecast() {
  # shellcheck disable=SC2086
  env -u VIRTUAL_ENV \
    ${ROUND_FORECAST_CLI:-uv run python -m bdbvhub.store.round_forecast} \
    --store "$1" --pin "$2" \
    || echo "::warning::could not look for a base forecast of $2"
}

# After `prepare`, MODEL and MODEL_ID come from the run's context.json,
# so every job of a run uses the values `prepare` resolved.
ctx_value() {
  python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" \
    "$WORK/inputs/context.json" "$1" 2> /dev/null || true
}
[ -n "$MODEL" ] || MODEL=$(ctx_value model)
[ -n "$MODEL_ID" ] || MODEL_ID=$(ctx_value model_id)

# Resubmission in the same forecast week: if the hub's main branch already
# has this model's file for the round, rewrite $1 as that file unchanged
# plus its rows, with one new forecast_date (the hub's rule). The hub's
# copy is read only, from raw GitHub, or from PREVIOUS_CHECKOUT (a local
# copy of the hub, for the dry run). Sets PREVIOUS_FILE when there is one
# and fails when the rows cannot be appended.
#   MODEL_ID, REFERENCE_DATE
append_previous() {
  local csv=$1 prev="$WORK/hub-previous.csv" args found
  PREVIOUS_FILE=""
  rm -f "$prev"
  args=(--model-id "$MODEL_ID" --reference-date "$REFERENCE_DATE" --out "$prev")
  if [ -n "${PREVIOUS_CHECKOUT:-}" ]; then
    args+=(--checkout "$PREVIOUS_CHECKOUT")
  fi
  found=$(sci python -m bdbvsubmission.forecast_date fetch "${args[@]}")
  [ "$found" = found ] || return 0
  sci python -m bdbvsubmission.forecast_date append --previous "$prev" \
    --new "$csv" --out "$csv.appended"
  mv "$csv.appended" "$csv"
  PREVIOUS_FILE=$prev
  export PREVIOUS_FILE
}

# Before `prepare`: the chosen model and the configured hub id, from the
# main repo. Called by `prepare` and by the gate's metadata step.
resolve_model() {
  # The renewal id's model: `[submission] model` in packages/bdbvhub/config/hub.toml.
  [ -n "$MODEL" ] || MODEL=$(python3 -c 'import sys, tomllib
print(tomllib.load(open(sys.argv[1], "rb"))["submission"]["model"])' \
    "${HUB_TOML:-$CI_DIR/../../packages/bdbvhub/config/hub.toml}")
  [ -n "$MODEL_ID" ] || MODEL_ID=$(cli hub-id)
}

# The number of chains in the sampler settings $1 (JSON; default 4).
sampler_chains() {
  python3 -c 'import json, sys
print(int(json.loads(sys.argv[1] or "{}").get("num_chains", 4)))' "${1:-}"
}

# XLA_FLAGS for a fit with the sampler settings $1: one XLA host device
# per chain, and at least one per CPU (CPUS overrides the count). NumPyro runs chains in parallel
# only when there are as many devices as chains; otherwise it runs them
# one after another. Other flags in XLA_FLAGS are kept.
xla_flags_for() {
  local chains cpus n rest
  chains=$(sampler_chains "${1:-}")
  cpus=${CPUS:-$(nproc 2> /dev/null || sysctl -n hw.ncpu 2> /dev/null || echo 1)}
  n=$(( chains > cpus ? chains : cpus ))
  rest=$(printf '%s' "${XLA_FLAGS:-}" \
    | sed -E 's/--xla_force_host_platform_device_count=[0-9]+//g; s/^ +//; s/ +$//')
  echo "${rest:+$rest }--xla_force_host_platform_device_count=$n"
}

# The round's window, so fit timeouts leave the gate time
# before it closes (packages/bdbvsubmission/policy.toml [timing]). Word-split on purpose.
deadline_args() {
  local args="--reference-date ${REFERENCE_DATE:-}"
  [ "${IGNORE_WINDOW:-false}" = true ] && args="$args --ignore-window"
  [ -n "${NOW:-}" ] && args="$args --now $NOW"
  echo "$args"
}

# Check out the ledger branch (LEDGER_BRANCH, default submission-ledger)
# as a worktree at $1, as a new orphan branch when there is none yet.
ledger_worktree() {
  local dir=$1 branch=${LEDGER_BRANCH:-submission-ledger}
  rm -rf "$dir"
  git worktree prune
  if git fetch -q --depth 1 origin "$branch" 2> /dev/null; then
    git worktree add -q -B "$branch" "$dir" FETCH_HEAD
  else
    git worktree add -q --orphan -b "$branch" "$dir"
  fi
}

# Copy a gate's small files to the ledger archive folder $2: provenance,
# PR body, the selected file and plot.
#   archive_gate GATE DEST
archive_gate() {
  local gate=$1 dest=$2 f
  [ -d "$gate" ] || return 0
  mkdir -p "$dest"
  for f in provenance.json provenance.md pr-body.md; do
    [ -f "$gate/$f" ] && cp "$gate/$f" "$dest/"
  done
  if [ -d "$gate/selected" ]; then
    for f in run.json checks.json fit-summary.json nowcast.png; do
      [ -f "$gate/selected/$f" ] && cp "$gate/selected/$f" "$dest/"
    done
    find "$gate/selected/submission" -name '*.csv' -exec cp {} "$dest/" \;
  fi
}

# Rewrite submissions.csv in the ledger checkout $1 from its state.json:
# each round's submitted model and chain start per hub id
# (bdbvsubmission.submissions).
submissions_table() {
  sci submissions-table --state "$1/state.json" --ledger "$1" \
    --policy "$POLICY" \
    --hub-config "${HUB_TOML:-$CI_DIR/../../packages/bdbvhub/config/hub.toml}" \
    --out "$1/submissions.csv"
}

# Write the ledger worktree $1 with the command after $2 (WRITER ARGS...),
# then commit it with message $2 and push it. A rejected push (the
# branch moved) fetches the branch, resets the worktree to it and runs
# the writer again on what it holds, up to LEDGER_PUSH_TRIES times
# (default 3), LEDGER_PUSH_WAIT seconds apart (default 5). With nothing
# to commit, nothing is pushed.
ledger_push() {
  local dir=$1 msg=$2 branch=${LEDGER_BRANCH:-submission-ledger} try
  local tries=${LEDGER_PUSH_TRIES:-3}
  local who=(-c user.name="github-actions[bot]"
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com")
  shift 2
  for ((try = 1; try <= tries; try++)); do
    "$@"
    git -C "$dir" add -A
    git -C "$dir" diff --cached --quiet && return 0
    git -C "$dir" "${who[@]}" commit -q -m "$msg"
    git -C "$dir" push -q origin "HEAD:$branch" && return 0
    [ "$try" -lt "$tries" ] || break
    echo "::warning::ledger push rejected (try $try of $tries); writing again"
    sleep "${LEDGER_PUSH_WAIT:-5}"
    git -C "$dir" fetch -q --depth 1 origin "$branch"
    git -C "$dir" reset -q --hard FETCH_HEAD
    git -C "$dir" clean -q -fd
  done
  echo "::error::ledger push failed after $tries tries"
  return 1
}

# A progress line for the live job log, with the time (UTC).
progress() {
  echo "[$(date -u +%H:%M:%S)] $*"
}

note() {
  echo "$*"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "$*" >> "$GITHUB_STEP_SUMMARY"
  fi
}
