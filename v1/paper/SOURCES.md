# Source verification log — PROMETHEUS

Every external claim in the paper is traced to a primary source here. Items
marked UNVERIFIED are not relied on in the paper body.

## Core inspiration (the video + the papers it covers)

- Video: bycloud, *"The Beginning of the End for AI Tokenization?"*,
  https://youtu.be/6RYD6yZVcUY (transcript captured 2026-11-30). Covers
  Cartesia's H-Net and their "From Tokens to Bytes" scaling-law follow-ups.
- H-Net paper: Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical
  Sequence Modeling*, arXiv:2507.07955, ICLR 2026. (Note: "H-Net: Hierarchical
  Reasoning" is not a real title — it is blog framing.)
- Cartesia, *From Tokens to Bytes I & II*, 28 Oct 2026.
  - I: 3.67B two-stage H-Net vs SmolLM3-3.08B; ~1T vs ~11T tokens; 7.6 vs 4.5
    bytes/position; 43% vs 8% encoder/LM-head FLOP split; DNA 5.95–7.06x;
    Prolog 5.37x; OOD-code median 3.10x.
  - II: loss-to-loss multipliers vs H-Net — BPE 1.28x compute / 1.61x
    loss-to-loss / 2.06x compounded; BPE-NP 1.89x/2.02x/3.82x; pure byte
    9.19x/1.05x/9.60x; pre-tokenization ablation 4.57 vs 6.03 bytes/token,
    +1.48x compute / +1.26x loss-to-loss.

## Prior byte / tokenization work (verified)

- BLT — Pagnoni et al., arXiv:2412.09871, ACL 2025.
- MEGABYTE — Yu et al., arXiv:2305.07185, NeurIPS 2023.
- SpaceByte — Slagle, arXiv:2404.14408, NeurIPS 2024 (~10x FLOPs to match
  subword at byte level).
- Charformer (GBST) — Tay et al., arXiv:2106.12672, ICLR 2022.
- CANINE — Clark et al., arXiv:2103.06874, TACL 2022 (character-level).
- ByT5 — Xue et al., arXiv:2105.13626, TACL 2022 (byte-level).
- Tokenization Falling Short — Chai et al., arXiv:2406.11687, EMNLP Findings 2024.
- Compute Optimal Tokenization — Limisiewicz et al., arXiv:2605.01188, 2026.
- H-Net++ — Zakershahrak & Ghodratnama, arXiv:2508.05628, 2025 (Persian;
  independent extension of dynamic chunking to a morphologically-rich language).

## African-language / fairness context (verified)

- Petrov et al., arXiv:2305.15425, NeurIPS 2023 (<=15x length gaps across
  languages; >4x even byte-level).
- The Token Tax, arXiv:2509.05486, 2025 (higher fertility => lower accuracy;
  doubling tokens => ~4x training cost).
- The African Language Tax, arXiv:2606.24460, 2026 — premiums vs English:
  Yoruba 1.82x, Igbo 2.12x, Hausa (Latin) 2.63x.
- InkubaLM — arXiv:2408.17024, 2024 (0.4B, 5 languages).
- IrokoBench — arXiv:2406.03368, 2024; AfroBench — arXiv:2311.07978, 2023;
  AfriQA — arXiv:2305.06897, 2023; MasakhaNER — arXiv:2103.11811, 2021;
  MENYO-20k — arXiv:2103.08647, 2021.
- NVIDIA x Cassava $700M, ~15,000 GPUs across 5 African countries (Nov 2025).
- Nigeria National AI Strategy (NAIS) 2024, NCAIR/NITDA, five pillars.

## What WE contribute (original to this paper)

1. **ANAMNESIS** — a loss-to-loss *transfer* evaluation on African languages
   and an *unseen* language (Igbo), at matched training-byte budget. To our
   knowledge the Cartesia loss-to-loss analysis has never been run on African
   languages. This is the headline original result.
2. **The LETHE GAP** — a named, measurable fairness metric: the token-cost
   premium a language pays under a given tokenizer relative to English.
3. **MOIRAI** — an independent, minimal, fully-reproducible reimplementation of
   learned dynamic byte chunking, released for study, evaluated on the
   multilingual/African setting.

Caveat we state plainly in the paper: our models are ~3.5M params trained on
~25M bytes on a single laptop — orders of magnitude below Cartesia's scale. We
report *directional* trends and *relative* representation effects, not absolute
capability, and we release all code/configs/data so the study is reproducible.
