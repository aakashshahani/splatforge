#!/usr/bin/env bash
# Make every finished scene searchable by text. If reproduce.sh is still running, wait
# for it first, so this can be started alongside it or after it.
# (Kept separate so the running queue's script is never edited mid-run.)

set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%F %T')] $*"; }

while pgrep -f "scripts/reproduce.sh" > /dev/null; do
  sleep 60
done

for id in truck train playroom drjohnson; do
  [ -f "outputs/$id/DONE" ] || continue
  [ -f "outputs/$id/SEMANTIC_DONE" ] && continue
  log "$id: building text search"
  if python -u scripts/build_semantic.py "outputs/$id" --id "$id" > "outputs/$id.semantic.log" 2>&1; then
    touch "outputs/$id/SEMANTIC_DONE"
    log "$id: $(tail -1 "outputs/$id.semantic.log")"
  else
    log "$id: text search FAILED (see outputs/$id.semantic.log)"
  fi
done
log "semantic queue finished"
