# arXiv submission bundle — PROMETHEUS

Files:
- prometheus.tex        (main source; compiles with pdflatex)
- fig3_loss_to_loss.png (Figure 1)
- README_ARXIV.md       (this file — do NOT upload)

## Submit
1. Go to https://arxiv.org/submit (needs an arXiv account + endorsement for cs.CL).
2. Primary category: cs.CL (Computation and Language). Cross-list: cs.LG.
3. Upload `prometheus.tar.gz` (contains prometheus.tex + fig3_loss_to_loss.png).
4. Title: "PROMETHEUS: Learned Representation and the ANAMNESIS Transfer Law for African Languages"
5. Authors: "Maximo AI Research" (or list named authors + Maximo AI Ltd affiliation).
6. License: CC-BY-4.0 recommended. Comments: "Preprint. Code: github.com/maximoai-co/prometheus"

## Compile locally / on Overleaf
`pdflatex prometheus.tex` (run twice for references). Or upload the .tex to Overleaf.

## Notes
- The paper is intentionally honest about scale (3.4–5.4M params, ~25M bytes, laptop).
- Numbers match research/prometheus/results/main.json exactly.
