#!/usr/bin/bash
# build the AUSSIE lessons-learned manual: ./build.sh  (refresh the figures first with ./collect_figures.sh)
cd "$(dirname "$0")"
/scratch/mjosef/miniforge3/envs/docs/bin/tectonic -X compile aussie_manual.tex && echo "wrote $(pwd)/aussie_manual.pdf"
