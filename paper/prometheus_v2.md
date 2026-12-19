# PROMETHEUS: What African Languages Pay for Tokenization, and What Learning to Cut Bytes Changes

**Daniel Jonah Johnson**
Lead AI Engineer, Maximo AI Research, Maximo AI Ltd, Lagos, Nigeria

Version 2, 3 December 2026. Replaces version 1; see [`ERRATA.md`](../ERRATA.md).
Code, data recipes, every run record and every number: <https://github.com/maximoai-co/prometheus>

---

## Abstract

Before a language model sees a sentence, its tokenizer decides how many positions
the sentence costs, and so how much compute, context and money. We measure that
cost for African languages and test whether learning where to cut text changes it.

**DELPHI-0** audits 17 tokenizers, from 15 public models and 2 controls we
trained, on the same 1,012 FLORES-200 sentences in all 56 African languages in
FLORES-200 and in English. Under the GPT-4o tokenizer (o200k) the median
African language costs 1.82× the tokens of English. 18 of 56 languages cost
more than 2×, and the two Tifinagh-script languages cost more than 10×. Among
the 12 tokenizers of recent general-purpose LLMs, medians run from 1.82× to
2.21×. Writing Yorùbá correctly, with its tone marks, costs 1.22× to 1.45× the
tokens of the same text stripped of them. The same Yorùbá in decomposed Unicode
(NFD) costs up to 2.10× the tokens of composed text (NFC). This matters in
practice because 27.6% of the FLORES-200 Yorùbá test sentences are themselves
not in NFC. Two widely used multilingual tokenizers, XLM-R and NLLB-200,
silently delete about 17% of Yorùbá tone marks when given decomposed input.

We then train byte-level (BYTE), subword (BPE-8k) and learned-chunking models
on English, Yorùbá, Hausa and Igbo. The learned-chunking model, **MOIRAI**, is
an open one-stage reimplementation of H-Net dynamic chunking. Training runs at
three sizes (3 to 33M parameters, 100M to 400M bytes) with three seeds each,
and every model sees exactly the same bytes. We evaluate on languages and a
script never seen in training.

At this scale, subword tokens give the lowest loss per unit of compute on the
training languages. Bytes transfer best to unseen Latin-script languages, and
at the largest size BPE falls behind the byte frontier there by 0.074 bits per
byte at equal compute. MOIRAI's router learns, with no vocabulary, to compress
English to 3.81 bytes per position (BPE-8k: 3.61). It keeps that compression
on languages it never saw: Swahili 3.53 bytes per position, against 2.39 for
the BPE trained on the same data. So a Swahili sentence costs MOIRAI 1.09× the
compute of its English translation, against 1.59× for BPE; for Amharic it is
2.20× against 6.32×. MOIRAI pays for this with a loss 0.019 to 0.033 bits per
byte above the byte frontier at equal compute on the training languages, and
the gap narrows with scale.

MOIRAI also starts 68% of its Amharic chunks in the middle of a character. A
parameter-free rule that forbids this (MOIRAI-U, a post-hoc ablation) leaves
loss on the training languages unchanged (+0.001 ± 0.000 bits per byte at the
largest size). It changes how compute is spent. Amharic chunks grow to 7.1
bytes, and two thirds of them now start at a word edge. An Amharic sentence
takes 0.87× the main-network positions of its English translation (BPE:
6.14×), and every language we test falls between 0.87× and 1.18× English.

All code, configurations, per-run records, figures and a claim-by-claim
verification guide (`CHECKS.md`) are public.

---

## 1. Introduction

Every frontier language model reads text through a tokenizer: a fixed
vocabulary of byte sequences, learned once from a training mix that is mostly
English. A language whose words the vocabulary did not see is cut into more,
shorter pieces. The cost compounds:
- more positions per sentence mean more compute per sentence;
- less text fits in the context window;
- a higher bill under per-token pricing;
- and, as earlier work has shown, lower accuracy (Petrov et al., 2023; Ahia
  et al., 2023; Lundin et al., 2025).

For the roughly 2,000 languages of Africa this is a design decision made
elsewhere, for other languages, whose costs fall here.

Two lines of work bear on it. Audits measure the premium: how many more tokens
a language needs than English for the same meaning (Petrov et al., 2023; Ahia
et al., 2023; Somide, 2026; Câmara, 2026). Architecture work asks whether the
tokenizer can be removed. Models read raw bytes (Xue et al., 2022), or group
bytes into patches by rule or by entropy (Yu et al., 2023; Slagle, 2024;
Pagnoni et al., 2025). Or they learn where to cut, end to end, as in H-Net's
dynamic chunking (Hwang, Wang & Gu, 2026). The two lines rarely meet. Audits
do not train models, and architecture papers report English, code and DNA,
not African languages.

PROMETHEUS joins them. It asks two questions. What do African languages pay
under today's tokenizers? And does a model that learns its own segmentation pay
less, on the languages it was trained on and on languages it has never seen?

**Contributions.**

1. **DELPHI-0**, a tokenizer audit across all 56 African languages in
   FLORES-200 and 17 tokenizers. Beyond token premiums it measures three costs
   earlier audits did not:
   - **the tone-mark tax:** tokens for correctly toned text against the same
     text stripped of tones;
   - **the Unicode-form tax:** NFD against NFC;
   - **tone-mark deletion by tokenizer normalisers,** with how much real text
     is exposed to it.
2. **A byte-matched comparison** of byte, subword and learned-chunking models:
   3 sizes × 3 seeds, the same bytes for every model, compute counted
   analytically, and evaluation on unseen languages at increasing distance.
3. **LETHE GAP:** cost per parallel sentence in main-network positions, FLOPs
   and bits, relative to English. It is defined for any representation,
   including learned chunkers that have no vocabulary.
4. **ANAMNESIS**, a loss-to-loss transfer analysis (Brandfonbrener et al.,
   2025) between seen and unseen African languages.
5. **A boundary analysis** of where learned chunking cuts African text, and a
   post-hoc constraint, MOIRAI-U, motivated by it.
6. **A public errata** for version 1 of this work (`ERRATA.md`), which made
   claims its own data did not support.

**What we do not claim.** Our models are small: at most 33M parameters and
400M training bytes. They are trained to compare representations under
controlled conditions, not to be useful models. H-Net's published gains appear
at larger scale, with Mamba-2 outer stages and stage-wise learning rates,
which we did not reproduce (§7). Our results say what learned chunking does at
small scale on these languages, not what it will do at frontier scale.

---

## 2. Related work

**Tokenization premiums.** Petrov et al. (2023) showed that tokenizers
introduce length disparities of up to 15× between languages for the same
content, and named the parity measure we build on. Ahia et al. (2023) showed
that speakers of many languages pay more for commercial API access and get
worse results. Lundin et al. (2025) related token fertility to downstream
accuracy, including for African languages. Somide (2026) audited 20 African
languages across 11 tokenizers using tokens per word. Câmara (2026) measured
the premium across 31 languages and 7 tokenizers on the Universal Declaration
of Human Rights. Tsvetkov & Kipnis (2024) proposed information parity, a
likelihood-based counterpart to token parity.

DELPHI-0 differs from these audits in four ways:
- coverage of every African language in FLORES-200;
- tokenizers released up to late 2026;
- a trained-tokenizer control;
- the tone-mark and Unicode-form measurements in §3.3 and §3.4.

**Beyond fixed tokens.**
- ByT5 (Xue et al., 2022) and CANINE (Clark et al., 2022) read bytes or
  characters directly.
- Charformer (Tay et al., 2022) learns soft subword blocks.
- MEGABYTE (Yu et al., 2023) and SpaceByte (Slagle, 2024) group bytes into
  fixed or rule-based patches.
- BLT (Pagnoni et al., 2025) cuts patches where a small model's next-byte
  entropy is high.
- H-Net (Hwang, Wang & Gu, 2026) learns boundaries end to end. A router
  compares adjacent encoder states, and a ratio loss sets the average chunk
  length. The chunks are processed by a main network and smoothed back to
  bytes.

MOIRAI follows H-Net's one-stage design (§4). Limisiewicz et al. (2026) study
compute-optimal tokenization, and Cartesia (2026a, 2026b) report scaling and
loss-to-loss comparisons of H-Net against BPE and bytes on English-centric
data.

**African language models.** Masakhane and others built the datasets on which
African NLP is measured (Adelani et al., 2021, 2024). AfriBERTa (Ogueji et al.,
2021) showed that small, targeted models can compete, and its corpus is our
training text. InkubaLM (Tonja et al., 2024) is a small generative model for
five African languages.

---

## 3. DELPHI-0: the tokenization tax on African languages

### 3.1 Setup

**Text.** FLORES-200 devtest (NLLB Team, 2022), 1,012 sentences translated
from the same English source into every language. Every language is scored on
identical meaning. We use all 56 African languages in FLORES-200, by language
and script, plus English, as distributed after Unicode NFC normalisation.

**Tokenizers.** We use the 15 public tokenizers below; each file is fetched
from its model's official repository, or a mirror recorded in the results file
where the official one is gated.
- OpenAI: o200k (GPT-4o and o-series) and cl100k (GPT-4).
- Meta: Llama 3, Llama 4, XLM-R and NLLB-200.
- Google: Gemma 3 and Gemma 4.
- Alibaba: Qwen3 and Qwen3.5.
- DeepSeek-V3.
- Mistral: Nemo (Tekken).
- GLM-4.5.
- SmolLM3.
- BLOOM.

The two controls are byte-level BPE tokenizers with 8k and 32k vocabularies.
We trained them on the same English-majority mixture as our models (§5.1):
50% English, one sixth each of Yorùbá, Hausa and Igbo.

**Measures.**
- *Premium*: a language's total tokens over all 1,012 sentences, divided by
  English's under the same tokenizer.
- *Character split rate*: the share of characters, or of non-ASCII
  characters, whose bytes are divided between two or more tokens.
- *Tone tax*: tokens for Yorùbá as written, divided by tokens for the same
  text with tone marks (grave, acute, macron, circumflex, caron, tilde)
  removed. Dots below are kept.
- *NFD/NFC*: tokens for the fully decomposed text over the composed text.
- *Round trip*: the share of tone marks still present after encoding and
  decoding.

All counts exclude special tokens. Script: `scripts/delphi_audit.py`.
Results: `results/delphi0.json`, `results/delphi0_premiums.csv`.

### 3.2 Token premiums

![DELPHI-0 premiums](../figures/fig5_delphi_premium.png)
*Figure 1. Tokens for the same 1,012 sentences relative to English, for three
tokenizers, on all 56 African languages in FLORES-200 (log scale).*

**Table A. Premium summary** (full table: `results/tables.md`, Table 9).

| tokenizer | median | mean | languages > 2× | > 3× | worst |
|---|---|---|---|---|---|
| GPT-4o / o-series (o200k) | 1.82× | 2.35× | 18 | 6 | 10.21× Tamasheq (Tifinagh) |
| GPT-4 (cl100k) | 2.21× | 2.85× | 44 | 9 | 10.10× Tamasheq (Tifinagh) |
| Llama 3 | 2.17× | 2.72× | 40 | 7 | 10.10× Tamasheq (Tifinagh) |
| Llama 4 | 1.99× | 2.26× | 27 | 5 | 7.67× Tamasheq (Tifinagh) |
| Gemma 4 | 1.94× | 2.09× | 22 | 3 | 5.18× Tamasheq (Tifinagh) |
| Qwen3.5 | 2.07× | 2.51× | 33 | 7 | 9.99× Tamasheq (Tifinagh) |
| DeepSeek-V3 | 2.13× | 2.61× | 41 | 7 | 10.15× Tamasheq (Tifinagh) |
| Mistral Nemo (Tekken) | 2.07× | 2.61× | 33 | 7 | 9.82× Central Atlas Tamazight |
| NLLB-200 | 1.34× | 1.40× | 3 | 0 | 2.54× Central Kanuri (Arabic) |
| PROMETHEUS-BPE 8k (control) | 1.85× | 2.48× | 14 | 10 | 7.73× Tamasheq (Tifinagh) |

Findings:

1. **No general-purpose LLM tokenizer we tested is near parity.** Across the
   12 (o200k, cl100k, Llama 3 and 4, Gemma 3 and 4, Qwen3 and 3.5, DeepSeek-V3,
   Tekken, GLM-4.5 and SmolLM3), the median African language costs 1.82× to
   2.21× English. o200k is the cheapest of them on 38 of the 56 languages,
   Gemma 4 (tied with Gemma 3) on 13, Tekken on 3 and Qwen3.5 on 2.
2. **Script decides the worst cases.** Ge'ez (Amharic, Tigrinya) and Tifinagh
   (Tamasheq, Central Atlas Tamazight) cost 5× to 10× under o200k, which
   splits 99.8% of non-ASCII Amharic characters across tokens. Gemma 4 splits
   none of them and charges Amharic 1.94×, against 5.78× for o200k. The gap is
   coverage, not language.
3. **The translation tokenizers are closest to parity.** NLLB-200 is the
   cheapest tokenizer on 49 of 56 languages among the 15 public ones. Part of
   this is its English: it spends 14% more tokens on English than o200k
   (30,641 vs 26,873), which lowers every ratio. On Yorùbá it is cheaper in
   absolute terms too: 46,369 tokens against 57,182.
4. **A small vocabulary trained on the language beats a large one that was
   not.** Our 8k control (a vocabulary 24 times smaller than o200k's) spends
   51,282 tokens on the Yorùbá devtest; o200k spends 57,182. With a 32k
   vocabulary the median premium rises (2.06× against 1.85×), because the
   extra merges mostly serve English.
5. **Shared vocabularies.** Llama 3 and SmolLM3 give identical counts on all
   57 languages. Gemma 3 and Gemma 4 differ by one token, on Zulu. Counted by
   vocabulary, then, the 15 public tokenizers are fewer than 15 independent
   measurements.

![DELPHI-0 heatmap](../figures/fig9_delphi_heatmap.png)
*Figure 2. The full audit: premium for every African language in FLORES-200
(rows) under 16 tokenizers (columns; Gemma 3 is omitted as it matches Gemma 4).
Darker is more expensive.*

For reference, Somide (2026) reports o200k figures for some of these languages
in tokens per word. Our figures are tokens per parallel sentence relative to
English, so the two are not interchangeable.

### 3.3 The tone-mark tax

Yorùbá marks tone on vowels and syllabic nasals (à, á, ā), and uses dots below
(ẹ, ọ, ṣ). Tone marks change meaning: *ọkọ́* (hoe), *ọkọ̀* (vehicle), *ọkọ*
(husband). Writing correctly is not optional for meaning, but it is expensive
for tokens.

| tokenizer | Yorùbá tone tax | Yorùbá NFD / NFC tokens | tone marks kept, NFD input |
|---|---|---|---|
| GPT-4o (o200k) | 1.45× | 1.41× | 100% |
| Mistral Nemo (Tekken) | 1.43× | 1.57× | 100% |
| Gemma 4 | 1.35× | 1.27× | 100% |
| Llama 4 | 1.32× | 1.23× | 100% |
| Qwen3.5 | 1.35× | 1.00× | 100% |
| BLOOM | 1.04× | 1.81× | 100% |
| XLM-R | 1.30× | 0.94× | 82.6% |
| NLLB-200 | 1.26× | 0.89× | 83.0% |
| PROMETHEUS-BPE 8k | 1.22× | 1.83× | 100% |
| PROMETHEUS-BPE 32k | 1.22× | 2.10× | 100% |

Correctly toned Yorùbá costs 22% to 45% more tokens than the same text without
tones under every tokenizer except BLOOM (4%). A writer who drops tones to save
tokens loses meaning: on our trained models, stripping tones lowers the bits
needed per sentence by about 10% (§6.6), and that information is gone.

![DELPHI-0 tokenizers](../figures/fig6_delphi_tokenizers.png)
*Figure 3. Median premium, Yorùbá tone tax, NFD/NFC token ratio and tone marks
kept on decomposed input, per tokenizer.*

### 3.4 The Unicode-form tax, and tone marks that disappear

Unicode lets *ọ́* be stored composed (ọ, then a combining acute) or fully
decomposed (o, combining dot below, combining acute). The two render
identically. Tokenizers do not treat them identically:
- **Qwen3 and Qwen3.5** normalise to NFC first and pay nothing (1.00×).
- **The byte-level tokenizers without normalisation** pay 1.15× (DeepSeek-V3)
  to 2.10× (our 32k control) more tokens for decomposed Yorùbá.
- **XLM-R and NLLB-200** pay *fewer* tokens on NFD (0.94×, 0.89×). The
  round-trip test shows why: their normalisers delete combining marks they
  cannot map. On decomposed Yorùbá, XLM-R keeps 82.6% of tone marks and
  NLLB-200 keeps 83.0%. 813 and 812 of the 1,012 sentences lose at least one
  tone mark.

Is decomposed text common enough to matter? We measured the raw files
(`scripts/unicode_forms.py`, Table 10):

| source | lines not NFC | toned lines not NFC |
|---|---|---|
| FLORES-200 devtest, Yorùbá | 27.6% | 33.1% |
| FLORES-200 devtest, Igbo | 5.0% | 51.0% |
| FLORES-200 devtest, Hausa | 0.0% | 0.0% |
| AfriBERTa train, Yorùbá | 7.3% | 11.0% |
| AfriBERTa train, Igbo | 1.5% | 7.5% |

![Unicode forms](../figures/fig11_unicode_forms.png)
*Figure 4. Left: share of lines not in composed Unicode, by source. Right:
Yorùbá FLORES sentences that lose at least one tone mark when encoded and
decoded by XLM-R and NLLB-200, as distributed and after decomposition.*

More than a quarter of the Yorùbá sentences in the standard multilingual
benchmark are not in NFC. On the devtest exactly as distributed, XLM-R drops
at least one tone mark in 74 of 1,012 Yorùbá sentences (99.7% of marks kept)
and NLLB-200 in 1. We recommend that anyone evaluating or training on Yorùbá
or Igbo normalise to NFC before tokenizing, and check that the tokenizer's
normaliser keeps combining marks.

---

## 4. Models

All three models share the same Transformer blocks:
- pre-norm;
- rotary position embeddings;
- GELU MLP with expansion 4;
- no biases;
- head size 64;
- causal attention.

They differ only in what one position of the main network represents.

**BYTE.** One position per UTF-8 byte; a 257-entry input embedding (256
bytes plus BOS) and a 256-way output.

**BPE-8k.** One position per token of a byte-level BPE with an 8,192-entry
vocabulary, trained on the training mixture. Input and output embeddings are
tied.

**MOIRAI** (one-stage dynamic chunking, after Hwang, Wang & Gu, 2026):

1. **Encoder.** Two Transformer layers at width *d*ₒ read bytes.
2. **Router.** At each byte *t* the router compares the encoder state with the
   one before it:
   *p*ₜ = ½ (1 − cos(*W*_q *h*ₜ, *W*_k *h*ₜ₋₁)), with *W*_q and *W*_k
   initialised to the identity. Byte *t* starts a chunk if *p*ₜ ≥ 0.5. The
   first position always starts one.
3. **Downsampling.** Each chunk is represented by the encoder state of its
   first byte, projected to the main width *d*.
4. **Main network.** *L* Transformer layers run over chunks.
5. **Dechunking.**
   - Chunk outputs are projected back to *d*ₒ.
   - They are smoothed causally with an exponential moving average whose rate
     is each chunk's *p*: *z̄*_c = *p*_c *z*_c + (1 − *p*_c) *z̄*_{c−1}.
     This is computed exactly as a lower-triangular matrix in log space.
   - Every byte reads the smoothed state of its own chunk. That state is
     multiplied by a straight-through confidence term (*p*ₜ at boundaries,
     1 − *p*ₜ elsewhere; value 1 in the forward pass, gradient to the router
     in the backward pass), and added to the encoder state as a residual.
6. **Decoder.** Two Transformer layers at *d*ₒ produce next-byte logits.
7. **Ratio loss.** The ratio loss of Hwang, Wang & Gu (2026) with target
   *N* = 4 bytes per chunk and weight α = 0.03 sets the average chunk length;
   BOS is excluded. MOIRAI computes it over the whole batch. MOIRAI-L computes
   it per sequence and averages.

Every model is strictly causal. `tests/test_causality.py` perturbs future bytes
and checks that no earlier logit changes, for every model and variant.

**MOIRAI-U** (post-hoc ablation, §6.8) adds one rule: a chunk may not start on
a UTF-8 continuation byte (0x80–0xBF), which would split a character. Nor may
it start on the lead byte (0xCC, 0xCD) of a combining diacritic in
U+0300–U+037F, which would separate a tone mark from its vowel. The rule reads
only the current input byte, so it stays causal (tested), and it has no
parameters. A side effect is that it also bars a chunk from starting at a
Greek character in U+0370–U+037F; none occur in our evaluation text.

---

## 5. Experimental setup

### 5.1 Data

**Training text.**

| language | source | bytes | epochs at size L |
|---|---|---|---|
| English | C4 validation shard (Raffel et al., 2020) | 92.7M | 2.2 |
| Yorùbá | AfriBERTa corpus, train | 28.2M | 2.4 |
| Hausa | AfriBERTa corpus, train | 60.0M | 1.1 |
| Igbo | AfriBERTa corpus, train | 43.3M | 1.5 |

Mixing weights are by bytes: English 50%, and one sixth each for Yorùbá, Hausa
and Igbo.

Processing:
1. Every line is normalised to NFC.
2. Duplicate lines are removed within each split (8, 3 and 5 lines for
   Yorùbá, Hausa and Igbo).
3. Held-out lines that also appear in training are removed from the held-out
   sets.
4. Any training line sharing a 13-word n-gram with a FLORES-200 sentence of
   the same language is dropped. None did.

`manifest.json` records the pinned source revisions, licences, byte counts and
SHA-256 of every file. `scripts/build_data.py` rebuilds them from the public
sources. We do not redistribute the corpora.

**Evaluation text.**
- *In-domain held-out*: 4 MB per language from the same sources, for the four
  training languages and for three languages never trained on.
  - **Nigerian Pidgin**, an English-lexified creole: near transfer.
  - **Swahili**, a Latin-script Bantu language: mid transfer.
  - **Amharic**, in Ge'ez script, whose byte patterns never occur in
    training: far transfer.

  At the end of training we score 512 windows of at most 512 bytes per
  language. Each window starts at a line start and ends at a space.
- *Parallel*: FLORES-200 devtest in English, Yorùbá, Hausa, Igbo, Swahili,
  Zulu, Somali and Amharic. We keep the 1,008 of 1,012 sentence ids whose
  every language and orthographic variant fits in 510 bytes, so that every
  language is scored on the same meaning.
- *Orthography stress test*: the same FLORES sentences in NFD, without tone
  marks, and fully ASCII-folded, for Yorùbá and Igbo; NFD and ASCII for Hausa.

### 5.2 Byte matching

Version 1 matched models in positions, so BPE saw 2.6 times more text (see
`ERRATA.md`). Here every model sees the same bytes:
- **The sampler** draws the same 512-byte windows for every representation.
- **BPE** receives exactly the tokens that cover each window
  (`tests/test_bytes_match.py` checks that tokens decode to the window's
  bytes). BYTE and every MOIRAI variant with the same seed train on identical
  batches, so their differences are paired.
- **Evaluation** scores every byte of every text from a BOS start, in bits
  per byte, identically for all models. BPE's bits are those of the tokens
  covering the same bytes.

### 5.3 Sizes and training

| size | main width *d* | main layers | MOIRAI *d*ₒ | training bytes | steps | peak LR |
|---|---|---|---|---|---|---|
| S | 256 | 4 | 192 | 100M | 3,051 | 2.0e-3 |
| M | 384 | 6 | 256 | 200M | 6,103 | 1.5e-3 |
| L | 512 | 8 | 384 | 400M | 12,207 | 1.0e-3 |

Training settings, the same for all three representations:
- batch of 64 windows of 512 bytes;
- AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices);
- 200 warm-up steps, then cosine decay to 10% of the peak;
- gradient clipping at 1.0;
- bfloat16 autocast.

One schedule per size was fixed before any run and used for every
representation. Nothing was tuned per model.

| | params S (non-emb.) | M | L |
|---|---|---|---|
| BYTE | 3.3M (3.2M) | 10.8M (10.7M) | 25.4M (25.3M) |
| BPE-8k | 5.2M (3.2M) | 13.8M (10.6M) | 29.4M (25.2M) |
| MOIRAI | 5.2M (5.1M) | 14.2M (14.2M) | 33.2M (33.1M) |

**Compute.** We count training FLOPs analytically: 3 × forward, with the
forward pass counting every matrix multiply, causal attention, the output
heads, MOIRAI's router, its projections and its smoothing matrix
(`prometheus/flops.py`). For MOIRAI the main network's cost depends on how many
chunks the router makes, so FLOPs are counted from the chunks actually made in
each batch. Comparisons in §6.1 are made at equal training FLOPs.

**Runs.** 3 seeds × 3 sizes × {BYTE, BPE-8k, MOIRAI}, plus MOIRAI-L at S and
M, plus MOIRAI-U at S, M and L: 42 runs in all, each on a single NVIDIA H100
80 GB GPU with PyTorch 2.15.0. Boundary statistics (§6.4, §6.8) were then
recomputed from the saved checkpoints on all 1,008 FLORES sentences per
language.

---

## 6. Results

Unless stated otherwise, numbers are means over 3 seeds in FLORES-200 bits per
byte (lower is better), ± one standard deviation. Every number below is in
`results/summary.json` or `results/tables.md`, and `CHECKS.md` maps 113 of them
to the key they come from.

### 6.1 The compute frontier

![Compute frontier](../figures/fig1_compute_frontier.png)
*Figure 5. Loss against training compute, for the training languages, unseen
Latin-script languages and unseen-script Amharic. Error bars: ±1 s.d. over
3 seeds.*

**Table B. FLORES-200 bits per byte at size L** (all sizes: `results/tables.md`, Table 1).

| model | train FLOPs | seen (en yo ha ig) | unseen Latin (sw zu so) | Amharic |
|---|---|---|---|---|
| BYTE | 6.57e16 | 1.767 ± 0.003 | 4.086 ± 0.012 | 7.13 ± 0.51 |
| BPE-8k | 2.04e16 | 1.772 ± 0.003 | 4.279 ± 0.032 | 4.15 ± 0.39 |
| MOIRAI | 3.66e16 | 1.821 ± 0.003 | 4.183 ± 0.055 | 8.20 ± 0.87 |

**Table C. Iso-FLOPs gaps.** Each model minus the BYTE frontier at the
model's own training compute (log-linear interpolation between sizes; *
marks extrapolation). Negative means the model is better.

| model | size | seen | unseen Latin |
|---|---|---|---|
| BPE-8k | M | −0.109 | −0.132 |
| BPE-8k | L | −0.064 | **+0.074** |
| MOIRAI | M | +0.033 | +0.091 |
| MOIRAI | L | +0.019 | +0.037 |

1. **On the training languages, subword tokens are the most
   compute-efficient.** BPE-8k is on the frontier at every size. At L it
   reaches 1.772 with 2.04e16 FLOPs. BYTE needs 6.57e16, 3.2 times as much,
   for 1.767.
2. **On unseen Latin-script languages the order flips as models grow.** From
   M to L, BYTE improves by 0.156 (4.242 → 4.086) and BPE by 0.046 (4.325 →
   4.279). At L, BPE is 0.074 bits per byte worse than the byte frontier at
   equal compute, and 0.193 worse than the byte model at equal data. A vocabulary fitted to the
   training languages becomes a liability on languages it did not fit.
3. **MOIRAI lies just above the byte frontier.** On seen languages it is
   0.033 above at M and 0.019 above at L; on unseen Latin, 0.091 and 0.037.
   The gap narrows with scale on both. Paired by seed on identical batches,
   MOIRAI minus BYTE at L is +0.054 ± 0.003 on seen languages, at 0.56 times
   the training FLOPs.
4. **Amharic is not a transfer result.** No model saw Ge'ez bytes in
   training. BYTE and MOIRAI score 7 to 10 bits per byte, near or above the
   8 bits of a uniform guess, with large seed variance (±0.5 to ±1.0). They
   are mis-calibrated on byte values they never saw. BPE scores 4.15. A
   plausible account, which we have not isolated: its single-byte tokens are
   rarely used in training, so its output distribution over them is flatter.
   We report Amharic for completeness and for compute (§6.3), not as evidence
   about transfer.

![Learning curves](../figures/fig10_learning_curves.png)
*Figure 6. Learning curves at size L on a fixed 300-sentence FLORES subset,
mean of 3 seeds (the first 10% of training is not shown).*

### 6.2 Paired differences

**Table D. Paired by seed on identical batches** (`results/tables.md`, Table 4).

| comparison | size | seen | unseen Latin | in-domain unseen |
|---|---|---|---|---|
| MOIRAI − BYTE | S | +0.043 ± 0.007 | +0.003 ± 0.077 | +0.111 ± 0.112 |
| MOIRAI − BYTE | M | +0.075 ± 0.012 | +0.199 ± 0.083 | +0.565 ± 0.313 |
| MOIRAI − BYTE | L | +0.054 ± 0.003 | +0.097 ± 0.066 | +0.374 ± 0.127 |
| MOIRAI-L − MOIRAI | S | −0.002 ± 0.006 | −0.000 ± 0.073 | +0.197 ± 0.133 |
| MOIRAI-L − MOIRAI | M | +0.000 ± 0.003 | −0.012 ± 0.051 | −0.197 ± 0.161 |

At equal data MOIRAI is consistently behind BYTE, by 2% to 4% on the training
languages, while spending 0.56 to 0.86 times the compute. Computing the ratio
loss per sequence (MOIRAI-L) rather than per batch changes nothing measurable
on seen or unseen Latin-script text.

### 6.3 LETHE GAP: what the same sentence costs

![LETHE GAP](../figures/fig3_lethe_gap.png)
*Figure 7. Compute and bits per FLORES sentence relative to the English
translation, at size L.*

**Table E. Bytes per main-network position at size L** (Table 12), and
compute per sentence relative to English (Table 6).

| language | seen in training | BPE-8k bytes/pos | MOIRAI bytes/pos | BPE-8k FLOPs vs en | MOIRAI FLOPs vs en | BYTE FLOPs vs en |
|---|---|---|---|---|---|---|
| English | yes | 3.61 | 3.81 | 1.00 | 1.00 | 1.00 |
| Yorùbá | yes | 3.27 | 3.93 | 1.41 | 1.26 | 1.28 |
| Hausa | yes | 3.29 | 3.68 | 1.18 | 1.09 | 1.07 |
| Igbo | yes | 3.55 | 4.35 | 1.24 | 1.15 | 1.22 |
| Swahili | no | 2.39 | 3.53 | 1.59 | 1.09 | 1.05 |
| Zulu | no | 2.16 | 3.46 | 1.89 | 1.18 | 1.13 |
| Somali | no | 2.25 | 3.16 | 1.85 | 1.27 | 1.15 |
| Amharic | no (unseen script) | 1.01 | 2.45 | 6.32 | 2.20 | 1.74 |

![Compression transfer](../figures/fig7_compression_transfer.png)
*Figure 8. Left: bytes per main-network position by language at size L (BYTE
is 1 by construction). Right: positions per FLORES sentence relative to the
English translation. Filled blue: MOIRAI; open blue: MOIRAI-U (§6.8).*

This is the clearest effect in the study. The BPE vocabulary compresses
English 3.61 bytes per token. On unseen languages that falls to 2.2 to 2.4,
and to 1.01 on Amharic, which is raw bytes. MOIRAI's router learned no
vocabulary, yet it compresses unseen Latin-script languages at 3.2 to 3.5
bytes per position and Amharic at 2.45.

The relative cost of a sentence therefore stays near the byte-level ratio,
which is set only by how many bytes the translation needs. Swahili costs
MOIRAI 1.09 times English against 1.59 for BPE; Zulu 1.18 against 1.89;
Amharic 2.20 against 6.32. MOIRAI gets tokenizer-like compression on English
and byte-like fairness across languages from one learned mechanism.

On the training languages MOIRAI compresses more than BPE as well. Yorùbá runs
at 3.93 bytes per position against 3.27, and Igbo at 4.35 against 3.55.

Bits per sentence relative to English (Table 6) are lowest for MOIRAI on six
of seven languages. But each ratio is taken against the model's own English,
and MOIRAI's English loss is the highest of the three. In absolute bits per
byte (Table 2), BYTE is best on every language at L. We therefore do not claim
an information-parity advantage.

### 6.4 Where MOIRAI cuts

**Table F. Boundary statistics at size L**, on all 1,008 FLORES sentences per
language, mean of 3 seeds (all sizes and variants: Table 8).

| language | bytes per chunk | chunks starting at a word edge | chunks starting inside a UTF-8 character |
|---|---|---|---|
| English | 3.80 | 70.3% | 0.1% |
| Yorùbá | 3.93 | 56.1% | 11.7% |
| Hausa | 3.67 | 77.6% | 0.4% |
| Igbo | 4.35 | 67.5% | 6.4% |
| Swahili | 3.53 | 61.3% | 0.2% |
| Zulu | 3.46 | 41.8% | 0.2% |
| Somali | 3.15 | 58.4% | 0.2% |
| Amharic | 2.45 | 12.0% | 68.3% |

Without being told where words are, the router starts 61% to 78% of English,
Hausa, Igbo and Swahili chunks at a word edge. On scripts and diacritics it
behaves differently:
- 68.3% of Amharic chunks (74.7% at M) begin on a UTF-8 continuation byte, in
  the middle of a three-byte Ge'ez character;
- so do 11.7% of Yorùbá chunks;
- and 4.1% of the 4,351 combining tone marks in the Yorùbá text start a chunk
  of their own, separated from their vowel. Igbo has only 16 combining marks
  in NFC, too few to report.

The router cuts where adjacent encoder states differ. Continuation bytes
belonging to never-seen or rarer characters differ sharply from their lead
bytes, so the router reads them as boundaries. This motivated MOIRAI-U (§6.8).

### 6.5 ANAMNESIS: loss-to-loss transfer

![ANAMNESIS](../figures/fig2_anamnesis_loss_to_loss.png)
*Figure 9. Unseen-language loss against seen-language loss across all
checkpoints (excluding the first 10% of training and the final evaluation,
which uses larger sets), with linear fits per representation.*

At a common seen-language loss of 1.845 bits per byte (in-domain), the fits
predict the following unseen Latin-script FLORES loss:

| representation | predicted unseen loss | slope |
|---|---|---|
| BYTE | 4.476 | 0.65 |
| BPE-8k | 4.541 | 0.56 |
| MOIRAI | 4.571 | 0.36 |

A representation that transferred better would sit lower at the same seen
loss, and MOIRAI does not. Its slope is also the flattest: unseen-language
loss falls 0.36 bits for every bit gained on seen languages, against 0.65
for BYTE. At this scale, learned chunking gives cheaper unseen-language
sentences (§6.3), not better-predicted ones.

### 6.6 Orthography stress test

**Table G. Cost relative to correct NFC text, at size L** (Table 7).

| text | BYTE FLOPs | BPE-8k FLOPs | MOIRAI FLOPs | bits (all models) |
|---|---|---|---|---|
| Yorùbá, NFD | 1.13 | 1.84 | 1.18 | 2.56 to 2.74 |
| Yorùbá, tones removed | 0.82 | 0.82 | 0.86 | 0.90 to 0.91 |
| Yorùbá, ASCII-folded | 0.72 | 0.83 | 0.78 | 0.91 to 0.93 |
| Igbo, NFD | 1.00 | 1.70 | 1.13 | 1.53 to 2.05 |

![Orthography](../figures/fig4_orthography.png)
*Figure 10. Compute and bits per sentence for altered orthographies, relative
to correct NFC text, at size L.*

Decomposed Yorùbá has 13% more bytes. It costs BPE 84% more compute, MOIRAI
18% and BYTE 13%: learned chunking absorbs the Unicode-form tax almost as well
as bytes do. Every model's loss on NFD is still 2.6 to 2.7 times higher,
because training text was normalised to NFC and no model learned decomposed
sequences. Normalising at input remains necessary.

Removing tone marks lowers bits per sentence by 9% to 10% for every model.
That is the information the marks carry, and it is lost when writers or
pipelines strip them.

### 6.7 Summary of the model comparison

At 3 to 33M parameters and up to 400M bytes:
- **BPE** is the most compute-efficient on the languages its vocabulary was
  fitted to, and falls behind bytes on languages it was not.
- **Bytes** transfer best.
- **MOIRAI** sits near the byte frontier on loss, slightly above it, with a
  gap that shrinks with scale. On compute it combines BPE's compression with
  the byte model's evenness across languages. That is what an African
  language pays per sentence, and it is the property this work set out to
  test.
- **MOIRAI-U** keeps MOIRAI's loss and brings every tested language within
  0.87× to 1.18× of English in main-network positions (§6.8).

### 6.8 MOIRAI-U: chunks that respect characters (post-hoc ablation)

§6.4 showed MOIRAI cutting inside characters, most of all in the script it
never saw. MOIRAI-U (§4) forbids that with one rule and no parameters. It was
trained with the same seeds, batches and schedule as MOIRAI, so the two are
paired. Because the rule was designed after we saw the boundary statistics, we
report it as an ablation, not as part of the planned comparison.

**Loss does not move.** Paired by seed at size L, MOIRAI-U minus MOIRAI is
+0.001 ± 0.000 bits per byte on the training languages and +0.001 ± 0.025 on
unseen Latin-script languages, at identical training FLOPs (3.66e16). At S and
M, MOIRAI-U is lower on unseen Latin-script languages by 0.049 ± 0.044 and
0.038 ± 0.055, within seed noise. On Amharic, the seed spread (±0.4 to ±1.0)
is larger than any difference.

**Compute moves a great deal.** The ratio loss fixes the average chunk length
across the whole training batch. Once chunks may no longer start inside
characters, MOIRAI-U spends fewer positions on text with multi-byte
characters and slightly more on English.

**Table H. MOIRAI against MOIRAI-U at size L** (all 1,008 FLORES sentences).

| language | bytes per chunk, MOIRAI | bytes per chunk, MOIRAI-U | word-edge starts, MOIRAI | word-edge starts, MOIRAI-U | positions vs English, MOIRAI | positions vs English, MOIRAI-U | positions vs English, BPE-8k |
|---|---|---|---|---|---|---|---|
| English | 3.80 | 3.56 | 70.3% | 59.7% | 1.00 | 1.00 | 1.00 |
| Yorùbá | 3.93 | 4.70 | 56.1% | 71.7% | 1.24 | 0.96 | 1.40 |
| Hausa | 3.67 | 3.85 | 77.6% | 76.4% | 1.11 | 0.99 | 1.18 |
| Igbo | 4.35 | 4.65 | 67.5% | 74.7% | 1.07 | 0.93 | 1.24 |
| Swahili | 3.53 | 3.64 | 61.3% | 61.5% | 1.13 | 1.02 | 1.59 |
| Zulu | 3.46 | 3.46 | 41.8% | 40.2% | 1.24 | 1.16 | 1.88 |
| Somali | 3.15 | 3.46 | 58.4% | 59.4% | 1.39 | 1.18 | 1.84 |
| Amharic | 2.45 | 7.12 | 12.0% | 65.5% | 2.68 | 0.87 | 6.14 |

![Boundaries](../figures/fig8_boundaries.png)
*Figure 11. Left: share of MOIRAI's chunks that start inside a UTF-8
character, by language, at size L. Right: share of chunks that start at a word
edge, for MOIRAI (solid) and MOIRAI-U (hatched).*

Three things stand out:
- **Amharic.** A sentence falls from 91.4 main-network positions under MOIRAI
  to 31.6 under MOIRAI-U, against 220.3 under BPE and 36.5 for its English
  translation. Chunks average 7.1 bytes, about two and a half Ge'ez
  characters.
- **Chunks align with words without being told where words are.** Amharic
  word-edge starts rise from 12.0% to 65.5%, and Yorùbá from 56.1% to 71.7%.
- **The effect grows with scale.** From S to M to L, MOIRAI-U's Amharic chunks
  lengthen from 5.0 to 5.8 to 7.1 bytes, and their word-edge share rises from
  43% to 50% to 65%.

Positions are what the main network pays for, and at larger scale the main
network dominates total compute. At our scale, MOIRAI's byte-level encoder and
decoder are still a large share of FLOPs. So in FLOPs per sentence relative to
English, MOIRAI-U's Amharic costs 1.32×: below the byte model's 1.74× and far
below BPE's 6.32×, but above parity.

What we have not shown is that the redistribution helps the model learn the
unseen language. Amharic loss stays dominated by never-seen byte values
(§6.1). The result is about cost: one rule removes most of the remaining LETHE
GAP in positions, and costs nothing in loss on the languages the model was
trained on.

---

## 7. Limitations

- **Scale.** At most 33M parameters and 400M bytes, with Yorùbá repeated 2.4
  times at size L. H-Net's reported advantages over BPE appear at hundreds of
  millions to billions of parameters (Hwang, Wang & Gu, 2026; Cartesia,
  2026a). Our frontier gaps may change sign at larger scale; we do not
  extrapolate.
- **Architecture.** MOIRAI uses Transformer layers in the encoder and
  decoder. H-Net uses Mamba-2 there, plus stage-wise learning-rate scaling,
  and reports both as important. We used one stage, not two, and a single
  schedule per size for all representations. That is fair across models, but
  it may handicap MOIRAI, whose published recipe is tuned differently.
- **Languages and domain.** Four training languages; three unseen
  Latin-script and one unseen-script evaluation language. FLORES-200 is
  translated text, and translations can be more literal or longer than
  native writing.
- **Premium as a ratio.** DELPHI-0 premiums are relative to each tokenizer's
  own English, so a tokenizer that is expensive on English looks fairer. We
  report absolute counts where it matters (§3.2).
- **Tokenizer files.** For gated or renamed repositories we used public
  mirrors with identical tokenizer files. The source of each file is recorded
  in `results/delphi0.json`.
- **MOIRAI-U is post hoc.** It was designed after seeing the boundary
  statistics of the main grid, so it is reported as an ablation, not as part
  of the pre-planned comparison.

---

## 8. Reproducing this work

```bash
# rebuild the corpora from pinned sources
python scripts/build_data.py --raw <raw> --out <processed> --fetch
# every model is causal; BPE tokens cover exactly the bytes
python tests/test_causality.py
PROMETHEUS_DATA=<processed> python tests/test_bytes_match.py
# DELPHI-0 and the Unicode-form study
python scripts/delphi_audit.py --data <processed> --out results/delphi0.json
python scripts/unicode_forms.py --raw <raw> --out results/unicode_forms.json
# the training grid, then MOIRAI-U, on Modal GPUs
modal run --detach scripts/modal_grid.py::grid --sizes S,M,L --seeds 0,1,2 --local-sizes S,M
modal run --detach scripts/modal_grid.py::grid --sizes "" --local-sizes "" --utf8-sizes S,M,L
modal volume get prometheus-runs /results results/runs --force
# boundary statistics on all FLORES sentences, from the saved checkpoints
modal run scripts/modal_grid.py::boundaries
# tables, figures and summary.json, then every number in this paper
python scripts/analyze.py
python scripts/check_claims.py
```

Each run writes a JSON record with its configuration, parameter counts,
training FLOPs, a learning curve with 10 checkpoints, and final evaluations
with boundary examples (`results/runs/`). `CHECKS.md` lists 113 numbers from
this paper with the file and key each comes from, and `scripts/check_claims.py`
recomputes all of them from the result files.

---

## 9. Conclusion

African languages pay a measurable tax under every general-purpose tokenizer
we tested: a median of 1.8× to 2.2× English, more than 10× for Tifinagh, 22%
to 45% extra for writing Yorùbá tones, and up to 2.1× more again when the text
is decomposed. Two widely used tokenizers delete a sixth of Yorùbá tone marks
from such text. Much of this is fixable today: normalise to NFC, keep
combining marks, cover the script, and train the vocabulary on the language.

Learning where to cut changes the shape of the tax. At small scale it does not
yet beat bytes or subwords on loss. But it compresses languages it has never
seen almost as well as English, so a sentence in Swahili or Zulu costs close
to what its byte length says, not what an English-fitted vocabulary says. With
one rule that keeps characters whole, an Amharic sentence costs fewer
main-network positions than its English translation, and the model's loss on
the languages it was trained on does not change.
Whether that holds, and whether the loss gap closes, at the scale where H-Net
reports its gains is the next experiment, and it is the one we intend to run.

---

## References

- Adelani, D. I., et al. (2021). MasakhaNER: Named entity recognition for African languages. *TACL*. arXiv:2103.11811.
- Adelani, D. I., et al. (2025). IrokoBench: A new benchmark for African languages in the age of large language models. *NAACL*. arXiv:2406.03368.
- Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D. R., Smith, N. A., & Tsvetkov, Y. (2023). Do all languages cost the same? Tokenization in the era of commercial language models. *EMNLP*. arXiv:2305.13707.
- Brandfonbrener, D., Anand, N., Vyas, N., Malach, E., & Kakade, S. (2025). Loss-to-loss prediction: Scaling laws for all datasets. *TMLR*. arXiv:2411.12925.
- Camara, P. (2026). Inherited weights: Measuring the tokenization premium and the sovereignty cost of language models for the Global South. arXiv:2611.13441.
- Cartesia Research (2026a). From tokens to bytes I: Scaling hierarchical networks. Technical blog, 28 October 2026.
- Cartesia Research (2026b). From tokens to bytes II: Learning from raw data. Technical blog, 28 October 2026.
- Clark, J. H., Garrette, D., Turc, I., & Wieting, J. (2022). CANINE: Pre-training an efficient tokenization-free encoder for language representation. *TACL*. arXiv:2103.06874.
- Hwang, S., Wang, B., & Gu, A. (2026). Dynamic chunking for end-to-end hierarchical sequence modeling. *ICLR*. arXiv:2507.07955.
- Limisiewicz, T., Pagnoni, A., Iyer, S., Lewis, M., Mehta, S., Liu, A., Li, M., Ghosh, G., & Zettlemoyer, L. (2026). Compute optimal tokenization. *TMLR*. arXiv:2605.01188.
- Lundin, J. M., Zhang, A., Karim, N., Louzan, H., Wei, V., Adelani, D., & Carroll, C. (2026). The token tax: Systematic bias in multilingual tokenization. *AfricaNLP 2026*. arXiv:2509.05486.
- NLLB Team (2022). No language left behind: Scaling human-centered machine translation. arXiv:2207.04672.
- Ogueji, K., Zhu, Y., & Lin, J. (2021). Small data? No problem! Exploring the viability of pretrained multilingual language models for low-resourced languages. *MRL Workshop, EMNLP*.
- Pagnoni, A., et al. (2025). Byte latent transformer: Patches scale better than tokens. *ACL*. arXiv:2412.09871.
- Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language model tokenizers introduce unfairness between languages. *NeurIPS*. arXiv:2305.15425.
- Raffel, C., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *JMLR*.
- Slagle, K. (2024). SpaceByte: Towards deleting tokenization from large language modeling. *NeurIPS*. arXiv:2404.14408.
- Somide, O. A. (2026). The African language tax: Quantifying the cost, latency, and context penalty of tokenizing African languages in frontier LLMs. arXiv:2606.24460.
- Tay, Y., et al. (2022). Charformer: Fast character transformers via gradient-based subword tokenization. *ICLR*. arXiv:2106.12672.
- Tonja, A. L., et al. (2024). InkubaLM: A small language model for low-resource African languages. arXiv:2408.17024.
- Tsvetkov, A., & Kipnis, A. (2024). Information parity: Measuring and predicting the multilingual capabilities of language models. *Findings of EMNLP*.
- Xue, L., et al. (2022). ByT5: Towards a token-free future with pre-trained byte-to-byte models. *TACL*. arXiv:2105.13626.
- Yu, L., Simig, D., Flaherty, C., Aghajanyan, A., Zettlemoyer, L., & Lewis, M. (2023). MEGABYTE: Predicting million-byte sequences with multiscale transformers. *NeurIPS*. arXiv:2305.07185.
