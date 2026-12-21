#!/usr/bin/env bash
# Reconcile the ledger with the hub: for each round given, record as
# submitted every hub model whose merged hub pull request the ledger does
# not record (bdbvsubmission.reconcile_ledger), rewrite submissions.csv
# and push the ledger branch. A dry run prints the change and pushes
# nothing.
#
#   reconcile.sh --round DATE [--round DATE ...] [--model-id ID ...]
#                [--produced-by LABEL]
#
#   DRY_RUN        false to push (default true)
#   LEDGER_BRANCH  default submission-ledger
#   GH_TOKEN       a token that can read the hub's pull requests
# shellcheck source=packages/bdbvsubmission/steps/lib.sh
source "$(dirname "$0")/lib.sh"

ledger="$WORK/reconcile-ledger"
ledger_worktree "$ledger"

write_reconciled() {
  sci reconcile-ledger --state "$ledger/state.json" "$@"
  submissions_table "$ledger"
}

if [ "${DRY_RUN:-true}" != false ]; then
  write_reconciled "$@"
  git -C "$ledger" --no-pager diff --stat
  git -C "$ledger" --no-pager diff -- state.json
  note "Dry run: the ledger was not pushed."
  exit 0
fi
ledger_push "$ledger" "Reconcile with the hub's merged pull requests" \
  write_reconciled "$@"
note "Ledger reconciled with the hub and pushed."
