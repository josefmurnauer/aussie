#!/usr/bin/bash
# After the four two-classifier chains (run_chain_2c.sh): AUSSIE evaluation with s1 / s3a from the two-classifier
# runs, then AUSSIE vs IBU vs TUnfold. Progress: tight_region/study/logs/finalize_2c.txt
#   tight_region/study/results_2c/          model.pdf, studies.pdf, summary.md, aussie_hists.npz
#   tight_region/study/binned/results_2c/   compare_<study>.pdf, generators_<study>.pdf, model_binned.pdf, summary.md
set -uo pipefail
AUSSIE=/scratch/mjosef/Unfolding/aussie
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python
LOG=$AUSSIE/tight_region/study/logs
ST=$LOG/finalize_2c.txt
cd "$AUSSIE"
log() { echo "$(date '+%F %T') $*" >> "$ST"; }
log "waiting for the four 2c chains"
for c in pythia_rep1 pythia_rep2 herwig_rep1 herwig_rep2; do
    until grep -q "chain finished" "$LOG/status_2c_$c.txt" 2>/dev/null; do
        grep -q FAILED "$LOG/status_2c_$c.txt" 2>/dev/null && { log "$c FAILED, stop"; exit 1; }
        sleep 300
    done
done
log "chains finished; AUSSIE evaluation"
OUT=tight_region/study/results_2c
mkdir -p "$OUT"
# predictions of the unchanged runs (s2, s3b, acceptance) are cached per run path and event fingerprint
[ -f "$OUT/predictions_cache.npz" ] || command cp -f tight_region/study/results/predictions_cache.npz "$OUT/"
$PY tight_region/study/evaluate_tight.py --subtraction 2c --device cuda:1 --out "$OUT" \
    > "$LOG/evaluate_2c.log" 2>&1 || { log "FAILED evaluation"; exit 1; }
log "comparison"
$PY tight_region/study/binned/compare_binned.py --aussie "$OUT/aussie_hists.npz" \
    --out tight_region/study/binned/results_2c > "$LOG/compare_2c.log" 2>&1 || { log "FAILED comparison"; exit 1; }
log "finished"
