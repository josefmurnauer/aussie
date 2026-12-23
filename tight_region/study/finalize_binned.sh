#!/usr/bin/bash
# Rerun of the binned part of finalize.sh (which lacked the "unfold" stage argument on 2026-12-17)
set -uo pipefail
cd /scratch/mjosef/Unfolding/aussie
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python; LOG=tight_region/study/logs; ST=$LOG/finalize.txt
log() { echo "$(date '+%F %T') $*" >> "$ST"; }
log "binned unfolding (rerun)"
$PY tight_region/study/binned/binned_tight.py unfold --aussie tight_region/study/results/aussie_hists.npz \
    > "$LOG/binned_final.log" 2>&1 || { log "FAILED binned unfolding"; exit 1; }
log "comparison"
$PY tight_region/study/binned/compare_binned.py --aussie tight_region/study/results/aussie_hists.npz \
    > "$LOG/compare_final.log" 2>&1 || { log "FAILED comparison"; exit 1; }
log "finished"
