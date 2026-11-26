# AUSSIE manual (lessons learned)

`aussie_manual.pdf` collects everything learned about AUSSIE unfolding for the WbWb analysis: method, evaluation pitfalls, network, jet and flavour inputs, closure, background, acceptance/efficiency, event selections, tracks, event weights and regularisation, technical notes, open questions.

It is a living document: extend it with every new study or lesson.

## Updating

1. Edit `aussie_manual.tex`:
   - add or extend the relevant chapter;
   - state the setup (samples, selection, events, run directory) and the key numbers;
   - update that chapter's "Lessons learned" box.
2. Add a line to the changelog table at the top, as `vN (date)`, and bump the version in `\date{...}`.
3. New figures go into `collect_figures.sh`, which copies them from `runs/...` into `figures/` under descriptive names. Then run:
   ```
   ./collect_figures.sh
   ```
   - It also refreshes the existing figures after re-evaluations.
   - The overview pages are matched to their studies automatically.
4. Build:
   ```
   ./build.sh
   ```
   This uses `tectonic` from `/scratch/mjosef/miniforge3/envs/docs`. The first run downloads LaTeX packages.

`\code{...}` typesets file and run names with line breaks. Write `%` as `\texttt{... \% ...}` instead.
