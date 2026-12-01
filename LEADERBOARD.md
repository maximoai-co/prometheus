# DELPHI-0 Live Leaderboard

**Living benchmark of what LLM tokenizers charge all 56 African languages in FLORES-200** (plus English, 1,012 parallel devtest sentences, NFC-normalised, special tokens excluded).

- **Interactive Leaderboard:** [https://huggingface.co/spaces/maximoai-co/delphi-leaderboard](https://huggingface.co/spaces/maximoai-co/delphi-leaderboard)
- **Submit a new tokenizer:** [Open a tokenizer submission issue](https://github.com/maximoai-co/prometheus/issues/new?template=submit-tokenizer.yml) or run `python scripts/add_tokenizer.py`
- **Dataset & raw counts:** [https://huggingface.co/datasets/maximoai-co/delphi-0](https://huggingface.co/datasets/maximoai-co/delphi-0)
- **Paper (PROMETHEUS v2):** [prometheus_v2.pdf](https://github.com/maximoai-co/prometheus/blob/main/paper/prometheus_v2.pdf)
- **Last updated:** 2026-12-01 (17 tokenizers audited)

## Summary table (sorted by median African language premium vs. English)

| Rank | Tokenizer | Developer | Group | Median vs. EN | Mean vs. EN | Worst language | >2× langs | Yorùbá tone tax | Yorùbá NFD vs. NFC | NFD tones kept |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| 1 | **NLLB-200** | Meta | Multilingual | **1.34×** | 1.40× | 2.54× (Central Kanuri (Arabic script)) | 3/56 | 1.26× | 0.89× | 83.0% |
| 2 | **XLM-R** | Meta | Multilingual | **1.65×** | 1.72× | 2.96× (Kabiyè) | 7/56 | 1.30× | 0.94× | 82.6% |
| 3 | **BLOOM** | BigScience | Multilingual | **1.81×** | 2.17× | 7.66× (Tamasheq (Tifinagh)) | 18/56 | 1.04× | 1.81× | 100.0% |
| 4 | **GPT-4o / o-series (o200k)** | OpenAI | Recent LLM | **1.82×** | 2.35× | 10.21× (Tamasheq (Tifinagh)) | 18/56 | 1.45× | 1.41× | 100.0% |
| 5 | **PROMETHEUS-BPE 8k (ours)** | Maximo AI | Trained Control | **1.85×** | 2.48× | 7.73× (Tamasheq (Tifinagh)) | 14/56 | 1.22× | 1.83× | 100.0% |
| 6 | **Gemma 3** | Google | Recent LLM | **1.94×** | 2.09× | 5.18× (Tamasheq (Tifinagh)) | 22/56 | 1.35× | 1.27× | 100.0% |
| 7 | **Gemma 4** | Google | Recent LLM | **1.94×** | 2.09× | 5.18× (Tamasheq (Tifinagh)) | 22/56 | 1.35× | 1.27× | 100.0% |
| 8 | **Llama 4** | Meta | Recent LLM | **1.99×** | 2.26× | 7.67× (Tamasheq (Tifinagh)) | 27/56 | 1.32× | 1.23× | 100.0% |
| 9 | **PROMETHEUS-BPE 32k (ours)** | Maximo AI | Trained Control | **2.06×** | 2.66× | 9.60× (Tamasheq (Tifinagh)) | 32/56 | 1.22× | 2.10× | 100.0% |
| 10 | **Mistral Nemo (Tekken)** | Mistral | Recent LLM | **2.07×** | 2.61× | 9.82× (Central Atlas Tamazight) | 33/56 | 1.43× | 1.57× | 100.0% |
| 11 | **Qwen3.5** | Alibaba | Recent LLM | **2.07×** | 2.51× | 9.99× (Tamasheq (Tifinagh)) | 33/56 | 1.35× | 1.00× | 100.0% |
| 12 | **Qwen3** | Alibaba | Recent LLM | **2.12×** | 2.33× | 5.29× (Tamasheq (Tifinagh)) | 37/56 | 1.37× | 1.00× | 100.0% |
| 13 | **DeepSeek-V3** | DeepSeek | Recent LLM | **2.13×** | 2.61× | 10.15× (Tamasheq (Tifinagh)) | 41/56 | 1.35× | 1.15× | 100.0% |
| 14 | **GLM-4.5** | Zhipu | Recent LLM | **2.16×** | 2.73× | 10.10× (Tamasheq (Tifinagh)) | 39/56 | 1.35× | 1.30× | 100.0% |
| 15 | **Llama 3** | Meta | Recent LLM | **2.17×** | 2.72× | 10.10× (Tamasheq (Tifinagh)) | 40/56 | 1.36× | 1.19× | 100.0% |
| 16 | **SmolLM3** | Hugging Face | Recent LLM | **2.17×** | 2.72× | 10.10× (Tamasheq (Tifinagh)) | 40/56 | 1.36× | 1.19× | 100.0% |
| 17 | **GPT-4 (cl100k)** | OpenAI | Recent LLM | **2.21×** | 2.85× | 10.10× (Tamasheq (Tifinagh)) | 44/56 | 1.37× | 1.20× | 100.0% |

## How to submit a new tokenizer

Whenever a lab ships a new model or tokenizer, anyone can submit it for inclusion:

1. **GitHub Issue (easiest):** Fill out the [Submit a Tokenizer](https://github.com/maximoai-co/prometheus/issues/new?template=submit-tokenizer.yml) form with the Hugging Face repo ID (containing `tokenizer.json`) or `tiktoken` encoding name.
2. **Pull Request (fastest):** Run the exact pinned protocol locally and open a PR:

```bash
python scripts/add_tokenizer.py \
  --name "Model Name" \
  --family "Organization" \
  --hf "org/model-repo" \
  --category recent_llm \
  --data /path/to/processed_flores
```

The script audits the tokenizer on all 56 African languages + English, runs the Yorùbá/Igbo/Hausa orthography and round-trip tone-mark checks, appends the result to `results/delphi0.json`, updates `results/delphi0_premiums.csv`, and rebuilds `leaderboard/data.json` and this file.

## Protocol guarantees

- **Parallel meaning:** Every tokenizer is evaluated on the exact same 1,012 FLORES-200 `devtest` sentences translated from the same English source.
- **Normalization:** Main premium counts use Unicode NFC; orthography tests explicitly compare NFC, NFD, tone-stripped, and ASCII-folded forms.
- **No special tokens:** Counts measure raw text tokens only (`add_special_tokens=False` / `encode_ordinary_batch`).
- **Absolute counts preserved:** Because premiums are ratios to each tokenizer's own English count, `results/delphi0.json` and the interactive leaderboard always expose raw token totals alongside premiums.
