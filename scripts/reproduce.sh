#!/usr/bin/env bash
# Train, evaluate and export every benchmark scene, then rebuild the site's data.
#
#   scripts/reproduce.sh            # all four scenes
#   SCENES="tandt/truck" scripts/reproduce.sh
#
# Finished scenes leave outputs/<id>/DONE and are skipped on the next run, so this
# can be stopped and restarted. A scene is only marked DONE once training, evaluation
# and export all worked; a failed scene is logged and the queue moves on. Everything
# printed here also goes to outputs/queue.log, which scripts/after_queue.sh reads.

set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCENES=${SCENES:-"tandt/truck tandt/train db/playroom db/drjohnson"}
# Splat cap. 2.5M fits Truck, Train and Playroom on a 4 GB card; Dr Johnson ran out of
# memory at 2.5M and was trained with 1.8M. MAX_GAUSSIANS=... overrides it for every scene.
DEFAULT_CAP=2500000
declare -A CAP=([drjohnson]=1800000)
declare -A TITLE=([truck]="Truck" [train]="Train" [playroom]="Playroom" [drjohnson]="Dr Johnson")

mkdir -p outputs
log() { echo "[$(date '+%F %T')] $*" | tee -a outputs/queue.log; }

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
      --timelapse-every 100 --max-gaussians "${MAX_GAUSSIANS:-${CAP[$id]:-$DEFAULT_CAP}}" --out "outputs/$id" > "outputs/$id.log" 2>&1; then
    log "$id: training FAILED (see outputs/$id.log)"
    continue
  fi
  log "$id: evaluating"
  if ! python -u scripts/evaluate.py "outputs/$id" --save-renders >> "outputs/$id.log" 2>&1; then
    log "$id: evaluation FAILED (see outputs/$id.log)"
    continue
  fi
  log "$id: exporting for the web"
  if ! python -u scripts/export_web.py "outputs/$id" --id "$id" --title "${TITLE[$id]:-$id}" \
      >> "outputs/$id.log" 2>&1; then
    log "$id: export FAILED (see outputs/$id.log)"
    continue
  fi
  touch "outputs/$id/DONE"
  done_ids+=("$id")
  log "$id: done ($(grep -a -o 'PSNR [0-9.]*  SSIM [0-9.]*  LPIPS [0-9.]*' "outputs/$id.log" | tail -1))"
done

# The slowest kernel version needs more memory than the final 2.0M-splat Truck leaves on a
# 4 GB card. The published numbers come from an earlier 1.78M-splat Truck run:
#   BENCH_RUN=outputs/archive/truck_v1 scripts/reproduce.sh
BENCH_RUN=${BENCH_RUN:-outputs/truck}
if [ -f "$BENCH_RUN/point_cloud.ply" ]; then
  log "benchmarking kernel versions on $BENCH_RUN"
  python -u scripts/bench_step.py "$BENCH_RUN" --old-rev 2af37af --steps 40 > outputs/bench.log 2>&1 \
    || log "bench FAILED (see outputs/bench.log)"
fi

if [ ${#done_ids[@]} -gt 0 ]; then
  log "building site data for: ${done_ids[*]}"
  python -u scripts/export_site.py --hero truck --runs "${done_ids[@]}" >> outputs/site.log 2>&1 \
    || log "site export FAILED"
fi
log "queue finished"
