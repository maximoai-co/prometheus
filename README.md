# PROMETHEUS v2

**What African languages pay for tokenization, and what learning to cut bytes changes.**

Daniel Jonah Johnson · Maximo AI Research, Maximo AI Ltd, Lagos · 3 December 2026

[DELPHI Live Leaderboard](https://huggingface.co/spaces/maximoai-co/delphi-leaderboard) · [Paper (Zenodo DOI)](https://doi.org/10.5281/zenodo.24750495) · [PDF](paper/prometheus_v2.pdf) · [Announcement](https://maximoai.co/news/prometheus-v2-what-african-languages-pay-for-tokenization) · [Every number, checked](CHECKS.md) · [v1 errata](ERRATA.md) · [Hugging Face](https://huggingface.co/maximoai-co)

---

Before a language model reads a sentence, its tokenizer decides how many
positions the sentence costs, and so how much compute, context and money it
takes. PROMETHEUS measures that cost for African languages. It then tests
whether a model that learns where to cut text, rather than using a fixed
vocabulary, changes who pays.

The release has two parts:

- **DELPHI-0**, an audit of 17 tokenizers on the same 1,012 FLORES-200 sentences
  in all 56 African languages in FLORES-200 and in English.
- **42 training runs**: byte-level, subword (BPE-8k) and learned-chunking
  (MOIRAI) language models at three sizes and three seeds. Every model sees
  exactly the same bytes.

![Premium per language under the GPT-4o tokenizer](figures/fig5_delphi_premium.png)

## What we found

**The tokenization tax**

| | |
|---|---|
| Median African language under the GPT-4o tokenizer (o200k) | **1.82×** the tokens of English |
| Languages above 2× under o200k | **18 of 56**; the two Tifinagh-script languages exceed **10×** |
| Medians across the 12 recent general-purpose LLM tokenizers | **1.82× to 2.21×** |
| Yorùbá with tone marks, against the same text without them | **1.22× to 1.45×** the tokens |
| Yorùbá in decomposed Unicode (NFD), against composed (NFC) | up to **2.10×** |
| FLORES-200 Yorùbá test sentences that are not in NFC | **27.6%** |
| Yorùbá tone marks XLM-R and NLLB-200 delete from NFD input | about **17%** |

**Learning where to cut** (size L, 33M parameters, 400M bytes)

- **Subword tokens give the lowest loss per unit of compute on the training
  languages.** On unseen Latin-script languages bytes transfer best. At size L,
  BPE falls 0.074 bits per byte behind the byte frontier there at equal compute.
- **MOIRAI compresses languages it never saw almost as well as English.** Its
  router learns, with no vocabulary, to compress English to 3.81 bytes per
  position (BPE-8k: 3.61) and Swahili to 3.53 (BPE-8k: 2.39). So a Swahili
  sentence costs MOIRAI 1.09× the compute of its English translation, against
  1.59× for BPE. For Amharic the figures are 2.20× against 6.32×.
- **The price** is a loss 0.019 to 0.033 bits per byte above the byte frontier at
  equal compute on the training languages. The gap narrows with scale.
- **One parameter-free rule** stops chunks from starting inside a character
  (MOIRAI-U). Loss on the training languages is unchanged (+0.001 ± 0.000 bits
  per byte). Amharic chunks grow from 2.45 to 7.1 bytes, and two thirds of them
  now start at a word edge. Every language we test costs between **0.87× and
  1.18×** the main-network positions of English. Under BPE, Amharic costs 6.14×.

![Bytes per position and positions per sentence, by language](figures/fig7_compression_transfer.png)

At this scale learned chunking does not yet beat bytes or subwords on loss. What
it changes is the shape of the tax. The [paper](paper/prometheus_v2.pdf) covers
the limits: scale, a one-stage design, Transformer rather than Mamba-2 layers,
and translated test text. The next experiment is the same comparison at the
scale where H-Net reports its gains.

## DELPHI-0 Live Leaderboard (living benchmark)

DELPHI-0 is maintained as a living public benchmark:

- **Interactive leaderboard:** [huggingface.co/spaces/maximoai-co/delphi-leaderboard](https://huggingface.co/spaces/maximoai-co/delphi-leaderboard) — compare all audited tokenizers across all 56 African languages, inspect Yorùbá/Igbo/Hausa tone-mark and Unicode NFD taxes, and estimate effective 128K context shrinkage.
- **Markdown table:** [LEADERBOARD.md](LEADERBOARD.md)
- **Submit a new tokenizer:** [open a tokenizer submission issue](https://github.com/maximoai-co/prometheus/issues/new?template=submit-tokenizer.yml) whenever a lab ships a new model, or run `scripts/add_tokenizer.py` locally and open a PR:

```bash
python scripts/add_tokenizer.py \
  --name "Model Name" --family "Organization" --hf "org/model-repo" \
  --category recent_llm --data <processed>
```

## Check it yourself

[CHECKS.md](CHECKS.md) lists every headline number in the paper with the
result file and key it comes from, and `scripts/check_claims.py` recomputes all
of them:

```bash
python scripts/check_claims.py          # 113 of 113 claims match the result files
```

## What is here

| Path | Contents |
|---|---|
| `paper/prometheus_v2.md`, `paper/prometheus_v2.pdf` | the paper; `paper/arxiv/` holds the LaTeX source |
| `report.html` | the same paper as a web page |
| `prometheus/` | data pipeline, models (BYTE, BPE, MOIRAI, MOIRAI-U), training and evaluation |
| `LEADERBOARD.md`, `leaderboard/` | live DELPHI-0 leaderboard table and static Hugging Face Space (`maximoai-co/delphi-leaderboard`) |
| `scripts/` | DELPHI-0 audit, `add_tokenizer.py`, `build_leaderboard.py`, Unicode study, Modal training grid, analysis, paper builds, claim checks |
| `tests/` | causality of every model; BPE tokens cover exactly the bytes the byte models see |
| `results/runs/` | one JSON record per training run: configuration, parameters, FLOPs, learning curve, final evaluations |
| `results/summary.json`, `results/tables.md` | aggregates behind every table and figure |
| `results/delphi0.json`, `results/delphi0_premiums.csv` | DELPHI-0 token counts and premiums per tokenizer and language |
| `results/unicode_forms.json`, `results/boundaries_full.json` | Unicode-form prevalence and round trips; chunk-boundary statistics |
| `figures/` | all figures, PNG and PDF |
| `v1/` | the first release, kept unchanged; see [ERRATA.md](ERRATA.md) for what was wrong with it |

## Reproduce

```bash
pip install -r requirements.txt
# rebuild the corpora from pinned sources (raw text is not redistributed here)
python scripts/build_data.py --raw <raw> --out <processed> --fetch
python tests/test_causality.py
PROMETHEUS_DATA=<processed> python tests/test_bytes_match.py
# DELPHI-0 and the Unicode-form study (CPU)
python scripts/delphi_audit.py --data <processed> --out results/delphi0.json
python scripts/unicode_forms.py --raw <raw> --out results/unicode_forms.json
# the 42 training runs on Modal GPUs, then boundary statistics from the checkpoints
modal run --detach scripts/modal_grid.py::grid --sizes S,M,L --seeds 0,1,2 --local-sizes S,M
modal run --detach scripts/modal_grid.py::grid --sizes "" --local-sizes "" --utf8-sizes S,M,L
modal volume get prometheus-runs /results results/runs --force
modal run scripts/modal_grid.py::boundaries
# tables, figures, summary.json, the paper, and the checks
python scripts/analyze.py
python scripts/build_report.py && python scripts/build_latex.py
python scripts/check_claims.py
```

Each run trains on one NVIDIA H100 80 GB GPU with PyTorch 2.15.0.

## Data and licences

- Training text: AfriBERTa corpus (Yorùbá, Hausa, Igbo; Apache-2.0) and C4
  English (ODC-BY).
- Evaluation: FLORES-200 devtest (CC BY-SA 4.0).
- Every source is pinned by revision and checksum in the manifest that
  `scripts/build_data.py` writes. We publish counts, scores and statistics, not
  the source text.
- Code: MIT. Paper, figures and results: CC BY 4.0.

## Cite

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

## About

**Maximo AI is Africa's frontier AI lab, built in Lagos, Nigeria.** We work
across the whole stack:

- **Models:** Maximo Atlas (Atlas 1.5, 1.5 Ultra Fast and 1.6 Preview), Maximo
  Pandora (3.9 Pro to 3.9 Nano; Pandora 4 Pro is coming), Maximo Cyber (Blue for
  defence, Red for authorised offensive work) and Maximo Decisions.
- **Platform:** the [Maximo API](https://maximoai.co/platform) and the
  [Syntax](https://maximoai.co/syntax) coding agent, whose CLI is
  [open source](https://github.com/maximoai-co/maximo-syntax-cli).
- **Products:** [Kydanet](https://kydanet.com), the social app where people and
  their AI Agents chat, post and build together, and the
  [MyTabulon](https://mytabulon.com) Coding Plan.
- **Research:** Maximo AI Research, which publishes the code, the data and every
  run behind each claim. PROMETHEUS v2 is its first full release.

[maximoai.co](https://maximoai.co) ·
[huggingface.co/maximoai-co](https://huggingface.co/maximoai-co) ·
[X @AskMaximoAI](https://x.com/AskMaximoAI) · researchers, engineers, partners
and investors: **dev@maximoai.co**
