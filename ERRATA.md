# PROMETHEUS v1: errata

PROMETHEUS v1 (the first public release, files now under [`v1/`](v1/)) had
errors in its claims, its protocol and its writing. PROMETHEUS v2 replaces it.
This file lists every problem we found, what it affected, how to check it from
the v1 files, and what v2 does instead. We would rather publish this list than
have someone else write it.

| # | Problem in v1 | Effect | How to check | What v2 does |
|---|---|---|---|---|
| 1 | **Self-contradicting Yorùbá claim.** The abstract quoted outside figures ("1.8× Yorùbá") and the README said Yorùbá "need[s] more tokens per byte than English" under standard BPE, but v1's own table shows Yorùbá at **0.96×** English under v1's BPE (which was trained on Yorùbá). The paper's worked example "Λ = 1.82 for Yorùbá" had no measurement behind it. | Headline claim not supported by v1's data. | `v1/results/tables.md` (LETHE GAP table); `v1/paper/prometheus_paper.md` §1, §3.3 | Every premium is measured by us (DELPHI-0, `results/delphi0.json`) on parallel FLORES-200 sentences. Outside numbers are quoted only as cross-checks, with the metric difference stated. |
| 2 | **BPE saw about 2.6× more bytes than BYTE and MOIRAI.** Runs were matched in steps of 512 *positions*, not in bytes: BYTE/MOIRAI saw 3,000 × 16 × 512 = 24.6M bytes, BPE about 63M (512 tokens × 2.55 bytes/token). At evaluation BPE was given up to 512 tokens (about 1.3 KB) of context against 256 bytes for the byte models, on different windows. Figure 2's x-axis said "bytes" but plotted BPE in tokens. | BPE's advantage in v1 is confounded with data and context. | `v1/configs/main.json` (steps, batch, ctx); `v1/code/train.py` `batches_tok`, `eval_bpb` | Byte-matched sampler: every model sees the same 512-byte windows, BPE gets exactly the tokens inside them (`prometheus/data.py`). Evaluation scores every byte of identical texts from a BOS start. `tests/test_bytes_match.py` checks that BPE tokens cover exactly the text bytes. |
| 3 | **The Igbo "transfer" test could not show transfer.** The Igbo eval file was 21.8 KB of Wikipedia *page markup* (HTML/JSON template code), and every model scored about 4.5 bits/byte on it, worse than `gzip -9` on the same file (3.34 bits/byte). | "Transfer to an unseen language" claims are unsupported. | `head -c 400 v1/data/eval/ig.txt`; `gzip -9c v1/data/eval/ig.txt \| wc -c` | 4 MB of clean held-out text per language (AfriBERTa, C4), decontaminated against training and FLORES; three unseen languages at increasing distance (Nigerian Pidgin, Swahili, Amharic); FLORES-200 parallel sentences in 8 languages; gzip/xz reference points reported. |
| 4 | **Differences within noise.** Tiny models (3 to 5M parameters), 2 seeds; the BYTE vs MOIRAI gap was inside seed variation. | No reliable ranking of BYTE vs MOIRAI. | `v1/results/main.json` | 3 sizes × 3 seeds per representation; mean ± standard deviation reported; comparisons made on a compute frontier (loss against training FLOPs). |
| 5 | **Unequal tuning and size.** MOIRAI was re-tuned after a weak first run (`v1/results/main_v1_moirai_weak.json`); BYTE and BPE were not. MOIRAI also had 62% more parameters than BYTE (5.43M vs 3.36M) for a 2.6% lower English bits/byte (2.630 vs 2.699). | The reported MOIRAI gain is within what extra tuning and size can buy. | `v1/results/tables.md` | One learning-rate schedule per size, fixed for all representations before any run. Parameters (total and non-embedding) and exact training FLOPs reported for every run, and results compared at equal FLOPs. |
| 6 | **Description did not match code.** The technical report (§5.4, "mean downsampling") and a code comment say each chunk is the *mean* of its bytes' encoder states. The code weights every byte by a gate whose forward value is 1 at a chunk's first byte and 0 elsewhere, then divides by the same gate, so each chunk vector equals the *first byte's* state (other bytes reach it only through the gradient). | Readers could not reproduce the method from the text. | `v1/paper/PROMETHEUS_Technical_Report.md` §5.4 vs `v1/code/train.py` (the `scatter_add_` of `h * keep`) | The paper describes what the code does (chunk-start state, as in H-Net), and the code is the reference. |
| 7 | **Data mix misstated.** The paper said "a 60/40 English/code mix plus Yorùbá and Hausa". The actual training text was English 1.45M, Yorùbá 2.19M, Hausa 0.68M and code 0.12M characters. | Setup section wrong. | `v1/paper/prometheus_paper.md` §3.2, §4 | `manifest.json` records every source (pinned revision, licence, sha256, byte count); the mix is stated by bytes and set in one place (`prometheus/langs.py`). |
| 8 | **Prior work under-credited.** The LETHE GAP was presented as a new metric; it is the tokenization premium / parity of Petrov et al. (NeurIPS 2023). An audit of 20 African languages across 11 tokenizers had already appeared (Somide, arXiv:2606.24460, June 2026). The claim that loss-to-loss transfer "has never been run on African languages" was not checked. | Overclaimed novelty. | `v1/paper/prometheus_paper.md` §1, §3.3 | Prior work is credited. LETHE GAP is kept as our name for a generalisation: cost in main-network positions and FLOPs per parallel sentence, defined for any representation, including learned chunkers that have no vocabulary. DELPHI-0 states what it adds over earlier audits (all 56 FLORES African languages, character-split rates, the tone-mark and Unicode-form tax, a trained-tokenizer control). |

## What stays from v1

The program, its names (PROMETHEUS, MOIRAI, ANAMNESIS, LETHE GAP, DELPHI) and
the question it asks: does learning where to cut text change what African
languages pay, and what models learn from them? v1 asked it; v2 is built to
answer it.

## PROMETHEUS v2: bibliography metadata corrections (20 December 2026)

An audit of all 23 references against the live arXiv API and ACL Anthology found
author-name and subtitle metadata errors in five entries (all cited papers and
arXiv identifiers exist; no experimental numbers or findings changed):

- **arXiv:2509.05486**: corrected author list to *Jessica M. Lundin, Ada Zhang,
  Nihal Karim, Hamza Louzan, Victor Wei, David Adelani, and Cody Carroll*,
  exact title to *The Token Tax: Systematic Bias in Multilingual Tokenization*,
  and venue to *AfricaNLP 2026*.
- **arXiv:2611.13441**: corrected author name to *Paulo Camara*.
- **arXiv:2605.01188**: removed an erroneous subtitle; exact title is *Compute
  Optimal Tokenization* (*TMLR*, 2026), with full 9-author list.
- **arXiv:2606.24460**: expanded author name to *Olaoye Anthony Somide*.
- **arXiv:2406.03368 (IrokoBench)**: updated venue to *NAACL 2025*.
