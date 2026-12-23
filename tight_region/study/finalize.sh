#!/usr/bin/bash
# Final step of the tight-region study, started in its own tmux server: wait for both Pythia chains, then
#   1. AUSSIE evaluation          -> tight_region/study/results/ (model.pdf, studies.pdf, summary.md, aussie_hists.npz)
#   2. binned IBU / TUnfold        with the bins of that file
#   3. AUSSIE vs TUnfold vs IBU    -> tight_region/study/binned/results/compare_<study>.pdf, model_binned.pdf, summary.md
# Progress: tight_region/study/logs/finalize.txt
set -uo pipefail
AUSSIE=/scratch/mjosef/Unfolding/aussie
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python
LOG=$AUSSIE/tight_region/study/logs
ST=$LOG/finalize.txt
cd "$AUSSIE"
log() { echo "$(date '+%F %T') $*" >> "$ST"; }
since=$(date '+%F %T')
log "waiting for the Pythia chains (FAILED lines after $since stop this script)"
for rep in 1 2; do
    f=$LOG/status_tight_pythia_rep$rep.txt
    until awk -v s="$since" '$1" "$2 >= s' "$f" | grep -q "chain finished"; do
        if awk -v s="$since" '$1" "$2 >= s' "$f" | grep -q FAILED; then log "pythia rep$rep FAILED, stop"; exit 1; fi
        sleep 120
    done
done
log "chains finished; AUSSIE evaluation"
$PY tight_region/study/evaluate_tight.py --device cuda:2 --out tight_region/study/results \
    > "$LOG/evaluate_final.log" 2>&1 || { log "FAILED evaluation"; exit 1; }
log "binned unfolding"
$PY tight_region/study/binned/binned_tight.py unfold --aussie tight_region/study/results/aussie_hists.npz \
    > "$LOG/binned_final.log" 2>&1 || { log "FAILED binned unfolding"; exit 1; }
log "comparison"
$PY tight_region/study/binned/compare_binned.py --aussie tight_region/study/results/aussie_hists.npz \
    > "$LOG/compare_final.log" 2>&1 || { log "FAILED comparison"; exit 1; }
log "finished"
