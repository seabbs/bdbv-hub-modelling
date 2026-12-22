#!/usr/bin/env bash
# Keep the hub pages current (rules/report.smk): `hub_rounds` when the
# hub's data change, `this_round` when they change, when the latest
# Submit run on main or its status changes, when the fit store moves,
# when a forecast is added to the newest round's checkpoint release or
# when a team's submission lands on the hub.
# Every POLL seconds (default 600) it writes what changed under
# <ROOT>/hub/ (head.txt: the hub's time-series.csv commit; round/run.txt:
# the run id and status; round/store.txt: the fit store's version;
# round/foundation.txt: the newest round's checkpoint release and its
# forecasts; round/submissions.txt: the hub's newest model-output commit),
# which reruns the rules that read it, and builds the targets. Run it
# from the workflow's worktree, for example under nohup; it never stops
# by itself.
#
#   POLL         seconds between checks
#   ONCE=true    check and build once, then exit (non-zero if a build
#                failed)
#   ALWAYS=true  build both reports whether or not anything moved
#                (Snakemake still skips what is up to date)
set -u
root=$(python3 workflow/flowlib/localconfig.py ROOT)
hub=InsightNet-US/BDBV-Modeling-Hub
repo=${REPO:-seabbs/bdbv-hub-modelling}
mkdir -p "$root/hub/round"

# Write VALUE to FILE when it differs; print 1 if it did.
update() {
  local file=$1 value=$2
  [ -n "$value" ] || return 0
  if [ "$value" != "$(cat "$file" 2>/dev/null)" ]; then
    echo "$value" > "$file"
    echo 1
  fi
}

# The newest round's checkpoint release (foundation-hub-submission-<date>)
# and the forecasts it holds, with when each was uploaded; nothing when
# GitHub does not answer.
round_forecasts() {
  local tag held
  tag=$(gh api \
    "repos/$repo/git/matching-refs/tags/foundation-hub-submission-" \
    --jq '.[-1].ref // empty | ltrimstr("refs/tags/")' 2>/dev/null)
  [ -n "$tag" ] || return 0
  held=$(gh api "repos/$repo/releases/tags/$tag" --jq '[.assets[]
    | select(.name | startswith("foundation-forecast-"))
    | "\(.name) \(.updated_at)"] | sort | join(" ")' 2>/dev/null) || return 0
  echo "$tag: ${held:-no forecast}"
}

build() {
  GITHUB_TOKEN=${GITHUB_TOKEN:-$(gh auth token 2>/dev/null)} \
    uv run --group paper snakemake -s workflow/Snakefile -c 1 "$@" ||
    { echo "$(date -u '+%F %T') $* failed"; failed=1; }
}

while :; do
  data=$(update "$root/hub/head.txt" "$(gh api \
    "repos/$hub/commits?path=target-data/time-series.csv&per_page=1" \
    --jq '.[0].sha' 2>/dev/null)")
  run=$(update "$root/hub/round/run.txt" "$(gh run list -R "$repo" \
    -w submit.yml -b main -L 1 --json databaseId,status,conclusion \
    --jq '.[0] | "\(.databaseId) \(.status) \(.conclusion)"' 2>/dev/null)")
  store=$(update "$root/hub/round/store.txt" \
    "$(uv run fit-store-artifact latest 2>/dev/null)")
  subs=$(update "$root/hub/round/submissions.txt" "$(gh api \
    "repos/$hub/commits?path=model-output&per_page=1" \
    --jq '.[0].sha' 2>/dev/null)")
  forecast=$(update "$root/hub/round/foundation.txt" "$(round_forecasts)")
  # `this_round_inputs` reads it, so it exists before GitHub answers.
  [ -e "$root/hub/round/foundation.txt" ] ||
    echo unknown > "$root/hub/round/foundation.txt"
  always=${ALWAYS:-false}
  failed=0
  if [ -n "$data" ] || [ "$always" = true ]; then
    echo "$(date -u '+%F %T') building hub_rounds"
    build hub_rounds
  fi
  if [ -n "$data$run$store$subs$forecast" ] || [ "$always" = true ]; then
    echo "$(date -u '+%F %T') building this_round"
    build this_round
  fi
  [ "${ONCE:-false}" = true ] && exit "$failed"
  sleep "${POLL:-600}"
done
