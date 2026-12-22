#!/usr/bin/env bash
# Pin the fine-tuned checkpoint whose stored forecast a hub round submits.
#
# Base: the round's own release, foundation-hub-submission-<reference
# date>, when it holds the HPC's base forecast at the round's origin, for
# this code and data. That is added to the fetched store
# (`round_forecast` in lib.sh), where `bdbvhub fit-store round-size` finds
# it. Otherwise the small
# size (`bdbvhub.store.store.FALLBACK_SIZE`), whose run's checkpoint CI's
# fit store forecasts with. The hub model id is the same either way; the
# stored forecast's checkpoint.json records which made it.
#
#   SIZE            the size, when chosen before (chronos takes the one
#                   await-fits chose); else chosen from the store
#   STORE           the fetched fit store (default output/fit-store)
#   AS_OF           the round's origin (the data vintage)
#   REFERENCE_DATE  the round
#
# Writes CHRONOS_SIZE, BDBV_CHRONOS_FT and BDBV_CHRONOS_ROUND to
# $GITHUB_ENV, and size=<size> to $GITHUB_OUTPUT.
# shellcheck source=packages/bdbvsubmission/steps/lib.sh
source "$(dirname "$0")/lib.sh"

: "${AS_OF:?}" "${REFERENCE_DATE:?}"
tag=$(cli finetuned-checkpoint --round "$REFERENCE_DATE") || tag=""
size=${SIZE:-}
if [ -z "$size" ]; then
  if [ -n "$tag" ]; then
    round_forecast "${STORE:-output/fit-store}" "$AS_OF=$tag"
  fi
  size=$(BDBV_CHRONOS_ROUND=${tag:+$AS_OF=$tag} cli fit-store round-size \
    --store "${STORE:-output/fit-store}" --origin "$AS_OF")
fi
if [ "$size" = base ]; then
  if [ -z "$tag" ]; then
    echo "::error::No foundation-hub-submission-$REFERENCE_DATE release for the base forecast"
    exit 1
  fi
  ft=$tag
  round="$AS_OF=$tag"
  note "Fine-tuned forecast: Chronos-3 base, the HPC's, of $tag."
else
  ft=$(CHRONOS_SIZE=$size cli finetuned-checkpoint)
  round=""
  echo "::warning::No HPC base forecast of foundation-hub-submission-$REFERENCE_DATE in the fit store, so the small checkpoint's (Chronos-3 $size) is submitted"
  note "Fine-tuned forecast: Chronos-3 $size ($ft), as the fit store has no HPC base forecast of foundation-hub-submission-$REFERENCE_DATE."
fi
{
  echo "CHRONOS_SIZE=$size"
  echo "BDBV_CHRONOS_FT=$ft"
  echo "BDBV_CHRONOS_ROUND=$round"
} >> "${GITHUB_ENV:?}"
echo "size=$size" >> "${GITHUB_OUTPUT:-/dev/null}"
