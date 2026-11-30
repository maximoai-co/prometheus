# PROMETHEUS — publishing & accounts plan

Goal: establish Maximo AI Research as a credible, citable AI research lab out of
Nigeria/Africa by publishing PROMETHEUS properly. This is the checklist of where
the work goes and which accounts the lab needs.

## 1. Artifacts (all built)

| Artifact | Location |
|---|---|
| Short paper (Markdown) | `paper/prometheus_paper.md` |
| Technical report (long) | `paper/PROMETHEUS_Technical_Report.md` |
| arXiv bundle (.tex + figure + .tar.gz) | `paper/arxiv/` |
| Launch blog post | `blog/prometheus_launch.md` |
| Code + data + results | `code/`, `data/`, `results/`, `figures/` |
| Citations + verification log | `paper/references.bib`, `paper/SOURCES.md` |
| Reproducible standalone repo | https://github.com/maximoai-co/prometheus |

## 2. Where to publish, and the accounts needed

| Platform | Handle / account | Status | What it gives us |
|---|---|---|---|
| **GitHub** `maximoai-co` | org | ✅ have; `prometheus` repo live | code, reproducibility |
| **Hugging Face** | org `maximoai` (free) | ⏳ creating — email `johnson@kydanet.com` | paper page, datasets, model cards; where ML researchers browse |
| **arXiv** | account + cs.CL endorsement | ⏳ bundle ready | the citable preprint (the single most important signal) |
| **Zenodo** | via GitHub login | todo | permanent DOI for the repo/report |
| **Google Scholar** | author/org profile | todo | discoverability, citation tracking |
| **X / Twitter** | `@maximoai` | todo | launch thread |
| **OpenReview** | profile | later | workshop submissions (e.g. AfricaNLP @ ICLR) |
| **LinkedIn** company page | Maximo AI Ltd | todo | institutional presence |

## 3. Hugging Face setup (org `maximoai`)

The name `maximoai` is available (verified 2026-11-30). Steps:

1. **Create the account** at https://huggingface.co/join with `johnson@kydanet.com`
   (set password, verify email). — *browser form pre-filled with the email.*
2. **Create the organization** `maximoai`: Settings → New organization → name
   `maximoai`, display name "Maximo AI", type Company, website maximoai.co.
3. **Publish the paper** as a Hugging Face **Paper page** (https://huggingface.co/papers)
   once the arXiv ID exists — HF Papers auto-pulls from arXiv and gives a
   discussion thread + citation.
4. **Publish datasets**: `maximoai/prometheus-corpora` (the en/yo/ha/ig/code
   slices) and `maximoai/prometheus-results` (the result JSON + figures), each with
   a dataset card.
5. **Publish model cards** for the BYTE / BPE / MOIRAI checkpoints once we host
   weights (small enough to host directly).

## 4. arXiv submission (the priority)

Bundle: `paper/arxiv/prometheus.tar.gz` (contains `prometheus.tex` +
`fig3_loss_to_loss.png`).

1. Create arXiv account; request **endorsement for cs.CL** (a colleague in the
   field, or via Masakhane / AfricaNLP community — they routinely endorse).
2. Category **cs.CL** (primary), cross-list **cs.LG**.
3. Upload the tarball; verify the auto-compiled PDF; submit.
4. After the arXiv ID is live: create the HF Paper page, add the DOI/Zenodo link
   to the README and paper, and post the launch thread.

## 5. Launch sequence (suggested)

1. arXiv preprint live → 2. HF Paper page + datasets → 3. GitHub repo README
   points to arXiv + HF → 4. X thread (use `blog/prometheus_launch.md`) →
5. LinkedIn + relevant communities (Masakhane, Deep Learning Indaba, AfricaNLP) →
6. Submit to **AfricaNLP workshop** at the next ICLR/ACL.

## 6. Positioning line

> **PROMETHEUS — learned representation, for everyone.**
> *Representation should be learned, not legislated — and judged by transfer, not by tokens.*

The differentiator: we are not claiming frontier scale. We are claiming a
*rigorous, open, reproducible* study of a question the frontier skipped — how
representation transfers to African languages — and we name and measure the
fairness cost (the LETHE GAP). That is a credible, defensible first paper for a
Nigerian lab.
