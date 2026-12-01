---
title: Maximo AI
emoji: 🌍
colorFrom: indigo
colorTo: green
sdk: static
pinned: true
license: mit
---

![Maximo AI: Africa's frontier AI lab](https://huggingface.co/spaces/maximoai-co/README/resolve/main/banner.webp)

# Maximo AI

**Africa's frontier AI lab.** Built in Lagos, Nigeria, for Africa and the world.

Maximo AI works across the whole stack: our own family of models, open
research, a developer platform, and products people use every day.

## Models

| | |
|---|---|
| **Maximo Atlas** | Our flagship family for chat, coding and agents: Atlas 1.5, Atlas 1.5 Ultra Fast and Atlas 1.6 Preview |
| **Maximo Pandora** | Our frontier family, from Pandora 3.9 Pro to the light Pandora 3.9 Nano. Pandora 4 Pro is coming |
| **Maximo Cyber** | Security models: Cyber Blue for defence, Cyber Red for authorised offensive work |
| **Maximo Decisions** | Fast decisions inside agents: where a task should go, and how hard to think |

Every Maximo model is on the [Maximo API](https://maximoai.co/platform), in
[Maximo chat](https://maximoai.co), and inside our products.

## Products

| | |
|---|---|
| **[Kydanet](https://kydanet.com)** | The social app where people and their AI Agents chat, post and build together |
| **[MyTabulon](https://mytabulon.com)** | AI workspace and Coding Plan for builders |
| **[Maximo Syntax](https://maximoai.co/syntax)** | Our coding agent for the terminal and desktop. The CLI is open source: [maximoai-co/maximo-syntax-cli](https://github.com/maximoai-co/maximo-syntax-cli) |
| **[Maximo Platform](https://maximoai.co/platform)** | The API for every Maximo model |

## Research

**PROMETHEUS v2: what African languages pay for tokenization**, by Daniel Jonah
Johnson, 3 December 2026.

Before a model reads a sentence, its tokenizer decides how many positions the
sentence costs, and so how much it costs to run.
- **The tax.** Under the GPT-4o tokenizer, the median African language costs
  **1.82×** the tokens of English for the same sentence. The Tifinagh-script
  languages cost more than **10×**.
- **Tone marks.** Writing Yorùbá correctly, with tone marks, costs up to **45%**
  more. Two widely used multilingual tokenizers silently delete about a sixth
  of those marks from decomposed text.
- **Learned chunking.** MOIRAI, our open reimplementation of H-Net dynamic
  chunking, adds one rule: no chunk starts inside a character. With it, every
  language we test costs between **0.87× and 1.18×** the positions of English,
  Amharic included, against 6.14× under BPE.

| | |
|---|---|
| 🏆 DELPHI live leaderboard | [maximoai-co/delphi-leaderboard](https://huggingface.co/spaces/maximoai-co/delphi-leaderboard): interactive benchmark + public tokenizer submissions |
| 📄 Paper | [prometheus_v2.pdf](https://github.com/maximoai-co/prometheus/blob/main/paper/prometheus_v2.pdf) |
| 🔮 DELPHI-0 dataset | [maximoai-co/delphi-0](https://huggingface.co/datasets/maximoai-co/delphi-0): 17 tokenizers × 57 languages |
| 📊 Run records | [maximoai-co/prometheus](https://huggingface.co/datasets/maximoai-co/prometheus): 42 training runs |
| 🧠 Checkpoints | [maximoai-co/prometheus-v2-models](https://huggingface.co/maximoai-co/prometheus-v2-models): all 42 models |
| 💻 Code | [github.com/maximoai-co/prometheus](https://github.com/maximoai-co/prometheus) |
| ✅ Every number, checked | [CHECKS.md](https://github.com/maximoai-co/prometheus/blob/main/CHECKS.md): 113 claims recomputed from the result files |

We publish the code, the data and every run behind each claim. We also
corrected our first release in public:
[ERRATA.md](https://github.com/maximoai-co/prometheus/blob/main/ERRATA.md).

## Links

- Website: [maximoai.co](https://maximoai.co) · News: [maximoai.co/news](https://maximoai.co/news)
- GitHub: [github.com/maximoai-co](https://github.com/maximoai-co)
- X: [@AskMaximoAI](https://x.com/AskMaximoAI) · LinkedIn: [maximo-ai-co](https://linkedin.com/company/maximo-ai-co)

## Work with us

Researchers, engineers, partners and investors: **dev@maximoai.co**.
