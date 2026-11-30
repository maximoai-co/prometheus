# PROMETHEUS — Maximo AI Research

> **Learned representation, for everyone.**
> *Representation should be learned, not legislated — and judged by transfer, not by tokens.*

PROMETHEUS is Maximo AI's research program on learned, equitable input
representation for language models, built for African languages. This directory
contains our first study: a controlled, fully reproducible comparison of three
input representations — **raw bytes**, **BPE**, and our **MOIRAI** learned
byte-chunker — and the first **loss-to-loss transfer** evaluation on African
languages, including an entirely unseen language.

> **Standalone reproducible release:** [github.com/maximoai-co/prometheus](https://github.com/maximoai-co/prometheus)
>
> **Hugging Face:** [@maximoai](https://huggingface.co/maximoai) · [org: maximoai-co](https://huggingface.co/maximoai-co)

---

## The naming architecture

Each part is named after a Greek myth, and each name is bound to a scientific
function:

| Name | Role | Meaning |
|---|---|---|
| **PROMETHEUS** | the program | the Titan who brought fire to humanity — *learned representation, for everyone* |
| **PROMETHEUS-1** | the model family | the first learned-representation LM |
| **MOIRAI** | the mechanism | the three Fates who measure, allot, and **cut the thread** — learned chunk boundaries |
| **ANAMNESIS** | the transfer law | Plato's recollection — how much of what a model learns carries to unseen data and languages |
| **DELPHI** | the benchmark (next) | the oracle — where we ask a representation the truth |
| **LETHE GAP** | the fairness metric | the river of forgetting — what a language pays in tokens under a tokenizer built for another language |

---

## What we found (headline)

1. **The LETHE GAP is real and measurable.** Under a standard BPE tokenizer,
   Yorùbá, Hausa and Igbo all need more tokens per byte than English — the token
   tax reproduces even in miniature, on our own data.
2. **Compression and transfer dissociate.** At a matched budget, the
   representation with the lowest loss on the training distribution is not
   automatically the one that transfers best to an *unseen* language (Igbo). This
   is the African-language instance of Cartesia's loss-to-loss finding.

Full numbers: [`results/tables.md`](results/tables.md) and
[`figures/`](figures/).

> **Scale, stated honestly.** ~3.5M params, ~25M bytes, one Apple-silicon
> laptop. We report *relative* representation effects and *directional* trends —
> not absolute capability. Everything is open so the study can be scaled.

---

## Layout

```
research/prometheus/
├── code/
│   ├── build_corpus.py   # assemble open corpora (Wikipedia + repo code)
│   ├── train.py          # BYTE / BPE / MOIRAI models + matched-budget training
│   └── analyze.py        # figures + result tables
├── configs/
│   ├── smoke.json        # 40-step sanity check
│   └── main.json         # the reported run (3000 steps x 2 seeds x 3 reps)
├── data/
│   ├── train/            # en, yo, ha, code
│   └── eval/             # en, yo, ha, code, ig (Igbo = UNSEEN language)
├── results/              # main.json (all curves), tables.md, main.log
├── figures/              # fig1..fig4
├── paper/
│   ├── prometheus_paper.md            # short paper
│   ├── PROMETHEUS_Technical_Report.md # long-form report
│   ├── references.bib                 # verified citations
│   └── SOURCES.md                     # source verification log
└── blog/
    └── prometheus_launch.md           # launch post
```

---

## Reproduce

Requires Python 3.11+, `torch`, `tokenizers`, `numpy`, `matplotlib`.

```bash
python research/prometheus/code/build_corpus.py --target-mb 2.5
python research/prometheus/code/train.py  --config research/prometheus/configs/main.json
python research/prometheus/code/analyze.py --results research/prometheus/results/main.json
```

`main.json` runs in minutes on a single laptop (MPS/CUDA/CPU auto-detected).

---

## The three representations

- **BYTE** — one position per raw byte. The pure byte-level baseline.
- **BPE** — a 2,048-token byte-level BPE learned on the training mix. The
  conventional subword baseline.
- **MOIRAI** — a learned, *causal* byte chunker: a small conv encoder emits a
  boundary probability per byte from cosine dissimilarity; bytes are grouped into
  chunks; a main Transformer runs over chunk means; each byte is predicted from
  the *previous* chunk's latent plus causal local context; trained with a
  compression-ratio penalty (`α = 0.03`, target ratio 4), following the
  dynamic-chunking objective.

See the paper for equations and the causality argument.

---

## Relation to prior work

PROMETHEUS builds directly on Cartesia's **H-Net** (*Dynamic Chunking for
End-to-End Hierarchical Sequence Modeling*, arXiv:2507.07955, ICLR 2026) and
their **loss-to-loss** scaling analyses (*From Tokens to Bytes I & II*, 2026),
and on the byte-level line of work (ByT5, CANINE, MEGABYTE, SpaceByte,
Charformer, BLT). Our contribution is to **run the loss-to-loss transfer
question on African languages** and to name and measure the fairness cost (the
LETHE GAP). Full citations in [`paper/references.bib`](paper/references.bib);
verification log in [`paper/SOURCES.md`](paper/SOURCES.md).

---

## License

Code: MIT. Corpora: Wikipedia is CC-BY-SA; code samples are from our own public
repository. See `LICENSE` at the repo root.

*Maximo AI Research · Maximo AI Ltd, Lagos, Nigeria · dev@maximoai.co*

## Links

- 🌐 Website: [maximoai.co](https://maximoai.co)
- 🤗 Hugging Face: [@maximoai](https://huggingface.co/maximoai) · [maximoai-co](https://huggingface.co/maximoai-co)
- 🐙 GitHub: [maximoai-co](https://github.com/maximoai-co) · [prometheus](https://github.com/maximoai-co/prometheus)
- 🐦 Twitter/X: [@AskMaximoAI](https://x.com/AskMaximoAI)
- 💼 LinkedIn: [maximo-ai-co](https://linkedin.com/company/maximo-ai-co)
