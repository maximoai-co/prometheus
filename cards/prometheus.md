---
license: cc-by-4.0
pretty_name: "PROMETHEUS v2: run records, results and figures"
language:
- en
- yo
- ha
- ig
- sw
- zu
- so
- am
- pcm
size_categories:
- n<1K
tags:
- tokenization
- byte-level
- dynamic-chunking
- h-net
- learned-chunking
- loss-to-loss
- african-languages
- yoruba
- hausa
- igbo
- amharic
- reproducibility
configs:
- config_name: runs
  data_files: runs.csv
  default: true
---

# PROMETHEUS v2: run records, results and figures

**42 language models trained on identical bytes: byte-level (BYTE), subword
(BPE-8k) and learned chunking (MOIRAI), at three sizes and three seeds.**

This repository holds every training record behind PROMETHEUS v2, together with
the aggregated results, the figures and the paper. It is the evidence for each
model claim in the paper.

[DELPHI live leaderboard](https://huggingface.co/spaces/maximoai-co/delphi-leaderboard) ·
[Paper (PDF)](paper/prometheus_v2.pdf) ·
[code](https://github.com/maximoai-co/prometheus) ·
[DELPHI-0 benchmark](https://huggingface.co/datasets/maximoai-co/delphi-0) ·
[checkpoints](https://huggingface.co/maximoai-co/prometheus-v2-models) ·
[every number, checked](https://github.com/maximoai-co/prometheus/blob/main/CHECKS.md)

![Bytes per position and positions per sentence, by language](figures/fig7_compression_transfer.png)

## What the runs show (size L, 33M parameters, 400M bytes)

| | BYTE | BPE-8k | MOIRAI | MOIRAI-U |
|---|---|---|---|---|
| FLORES-200 bits per byte, seen languages (en yo ha ig) | 1.767 | 1.772 | 1.821 | 1.822 |
| unseen Latin-script languages (sw zu so) | 4.086 | 4.279 | 4.183 | 4.184 |
| training FLOPs | 6.57e16 | 2.04e16 | 3.66e16 | 3.66e16 |
| bytes per main-network position, English | 1 | 3.61 | 3.81 | 3.56 |
| bytes per position, Swahili (never seen) | 1 | 2.39 | 3.53 | 3.64 |
| compute per Amharic sentence vs its English translation | 1.74× | 6.32× | 2.20× | 1.32× |

The paper draws four conclusions from these runs:
- Subword tokens give the lowest loss per unit of compute on the training
  languages.
- Bytes transfer best to unseen Latin-script languages. At size L, BPE falls
  0.074 bits per byte behind the byte frontier there.
- MOIRAI's router learns with no vocabulary, and keeps its compression on
  languages it never saw. Its loss is 0.019 to 0.033 bits per byte above the
  byte frontier at equal compute, and the gap narrows with scale.
- MOIRAI-U adds a parameter-free rule: no chunk starts inside a character. Loss
  on the training languages stays the same, and every test language falls
  between 0.87× and 1.18× the main-network positions of English.

## Files

| Path | Contents |
|---|---|
| `runs.csv` | one row per run: size, representation, seed, parameters, training FLOPs, FLORES-200 and in-domain bits per byte for every language, bytes per position |
| `runs/*.json` | the full record of each run: configuration, schedule, a 10-point learning curve, final evaluations, orthography tests, chunk-boundary statistics with examples |
| `summary.json`, `tables.md` | means and standard deviations over seeds, paired differences, iso-FLOPs gaps, loss-to-loss fits, LETHE GAP |
| `boundaries_full.json` | chunk-boundary statistics of every MOIRAI checkpoint on all 1,008 FLORES sentences per language |
| `figures/` | every figure in the paper, PNG and PDF |
| `paper/prometheus_v2.pdf` | the paper |
| `v1/` | the first PROMETHEUS release, kept unchanged for the record. See the note below |

## Setup in brief

- **Training text:** English (C4, ODC-BY), and Yorùbá, Hausa and Igbo from the
  AfriBERTa corpus (Apache-2.0).
- **Evaluation:** FLORES-200 devtest (CC BY-SA 4.0) in 8 languages: the four
  training languages, three unseen Latin-script languages, and Amharic in an
  unseen script.
- **Byte matching:** every model reads the same 512-byte windows. BPE gets
  exactly the tokens inside each window.
- **Sizes:** S, M and L run up to 33M parameters and 400M bytes. Each has one
  learning-rate schedule, fixed for all representations before any run.
- **MOIRAI:** a one-stage reimplementation of H-Net dynamic chunking (Hwang,
  Wang & Gu), with a cosine router, chunk-start downsampling, an EMA dechunker
  and a ratio loss with N = 4.

Each run trained on one NVIDIA H100 80 GB GPU with PyTorch 2.15.0. The code that
produced every record is at
[github.com/maximoai-co/prometheus](https://github.com/maximoai-co/prometheus).

## About `v1/`

PROMETHEUS v1 was the first public release of this program. It had errors:
- BPE saw about 2.6 times more bytes than the other models;
- the unseen-language test file was Wikipedia page markup;
- the differences were within seed noise.

The full list, and how v2 fixes each one, is in
[ERRATA.md](https://github.com/maximoai-co/prometheus/blob/main/ERRATA.md). The
v1 files stay here unchanged so the errata can be checked. Do not cite v1
results. Its text slices under `v1/data/` are Wikipedia text, CC BY-SA 4.0.

## Citation

```bibtex
@misc{johnson2026prometheus,
  title  = {{PROMETHEUS}: What African Languages Pay for Tokenization, and What Learning to Cut Bytes Changes},
  author = {Johnson, Daniel Jonah},
  year   = {2026},
  month  = dec,
  institution = {Maximo AI Research, Maximo AI Ltd},
  url    = {https://github.com/maximoai-co/prometheus}
}
```

---

**About Maximo AI.** Africa's frontier AI lab, built in Lagos, Nigeria. We build our own models (Maximo Atlas, Pandora, Cyber and Decisions), the [Maximo API](https://maximoai.co/platform) and the [Syntax](https://maximoai.co/syntax) coding agent, and the products [Kydanet](https://kydanet.com) and the [MyTabulon](https://mytabulon.com) Coding Plan. Maximo AI Research publishes the code, the data and every run behind each claim. [maximoai.co](https://maximoai.co) · [huggingface.co/maximoai-co](https://huggingface.co/maximoai-co) · dev@maximoai.co
