#!/usr/bin/env bash
# Train, evaluate and export every benchmark scene, then rebuild the site's data.
#
#   scripts/reproduce.sh            # all four scenes
#   SCENES="tandt/truck" scripts/reproduce.sh
#
# Finished scenes leave outputs/<id>/DONE and are skipped on the next run, so this
# can be stopped and restarted. A failed scene is logged and the queue moves on.

set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCENES=${SCENES:-"tandt/truck tandt/train db/playroom db/drjohnson"}
# a lower cap keeps the biggest scenes inside a 4 GB card (Dr Johnson ran out at 2.5M)
MAX_GAUSSIANS=${MAX_GAUSSIANS:-2500000}
declare -A TITLE=([truck]="Truck" [train]="Train" [playroom]="Playroom" [drjohnson]="Dr Johnson")

log() { echo "[$(date '+%F %T')] $*"; }

done_ids=()
for s in $SCENES; do
  id=$(basename "$s")
  if [ -f "outputs/$id/DONE" ]; then
    log "$id already done"
    done_ids+=("$id")
    continue
  fi
  log "$id: training"
  if ! python -u scripts/train.py "data/$s" --downscale 1 --iters 30000 --eval-every 7000 \
      --timelapse-every 100 --max-gaussians "$MAX_GAUSSIANS" --out "outputs/$id" > "outputs/$id.log" 2>&1; then
    log "$id: training FAILED (see outputs/$id.log)"
    continue
  fi
  log "$id: evaluating"
  python -u scripts/evaluate.py "outputs/$id" --save-renders >> "outputs/$id.log" 2>&1 \
    || log "$id: evaluation FAILED"
  log "$id: exporting for the web"
  python -u scripts/export_web.py "outputs/$id" --id "$id" --title "${TITLE[$id]:-$id}" \
    >> "outputs/$id.log" 2>&1 || log "$id: export FAILED"
  touch "outputs/$id/DONE"
  done_ids+=("$id")
  log "$id: done ($(grep -a -o 'PSNR [0-9.]*  SSIM [0-9.]*  LPIPS [0-9.]*' "outputs/$id.log" | tail -1))"
done

if [ -f outputs/truck/DONE ]; then
  log "benchmarking kernel versions on truck"
  python -u scripts/bench_step.py outputs/truck --old-rev 2af37af --steps 40 > outputs/bench.log 2>&1 \
    || log "bench FAILED"
fi

if [ ${#done_ids[@]} -gt 0 ]; then
  log "building site data for: ${done_ids[*]}"
  python -u scripts/export_site.py --hero truck --runs "${done_ids[@]}" >> outputs/site.log 2>&1 \
    || log "site export FAILED"
fi
log "queue finished"
