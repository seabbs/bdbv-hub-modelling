#!/usr/bin/env bash
# Empty a JAX compile cache folder once it holds more than CAP_GB, so the
# cache simulation batches share stays bounded.
#
#   workflow/scripts/trim_jax_cache.sh FOLDER CAP_GB
#
# The cache runs with no cap of JAX's own, as JAX's cap scans the whole
# folder on every write. Only JAX's entry files (*-cache, *-atime) are
# removed; a batch reading one as it goes compiles it again. An empty
# FOLDER, or one not there yet, does nothing.
#
# Batches running at once share the folder, so another batch may empty it
# while this one measures or empties it: `du` and `find` then meet files
# gone mid-scan and exit non-zero. That never fails the batch; a size not
# measured counts as 0 (nothing removed this time).
set -euo pipefail
folder=$1
cap_gb=$2
[ -n "$folder" ] && [ -d "$folder" ] || exit 0
used_kb=$(du -sk "$folder" 2>/dev/null | cut -f1) || true
case "$used_kb" in '' | *[!0-9]*) used_kb=0 ;; esac
cap_kb=$(awk -v gb="$cap_gb" 'BEGIN {print int(gb * 1000000)}')
if [ "$used_kb" -gt "$cap_kb" ]; then
  find "$folder" -maxdepth 1 -type f \( -name '*-cache' -o -name '*-atime' \) \
    -delete 2>/dev/null || true
fi
