# PROMETHEUS: Learned Representation and the ANAMNESIS Transfer Law for African Languages

**Maximo AI Research**
Maximo AI Ltd, Lagos, Nigeria
<dev@maximoai.co>

*Preprint — 30 November 2026*

---

## Abstract

Modern large language models read text through **tokens** — fixed subword units
produced by a tokenizer such as BPE. Tokenization compresses text so the model
runs fewer, larger positions, which is why nearly every frontier model depends
on it. But tokenization is also *legislated*, not *learned*: the segmentation is
frozen before the model sees a single example, and it embeds the statistics of
whatever language it was trained on. For African languages this is not a
neutral design choice. Recent audits show that the same meaning costs **1.8×**
(Yorùbá), **2.1×** (Igbo) and **2.6×** (Hausa) more tokens than English under
frontier tokenizers [Petrov et al., 2023; Somide, 2026], and that higher token
fertility is associated with *lower* downstream accuracy [The Token Tax, 2025].
Africa pays a token tax on its own languages.

Cartesia's **H-Net** showed that a model can *learn* where to place boundaries —
grouping raw bytes into variable-length chunks end-to-end — and that such models
are more compute-efficient and, crucially, transfer better from pre-training to
downstream tasks (their "loss-to-loss" scaling analysis). That analysis was run
on English, code, DNA and a handful of programming languages. **It has never
been run on African languages.**

This paper introduces **PROMETHEUS**, Maximo AI's research program on learned,
equitable representation, and reports three contributions. (1) **ANAMNESIS**, a
loss-to-loss *transfer* evaluation of three input representations — raw **bytes**,
**BPE**, and our **MOIRAI** learned chunker — at a *matched* training budget, on
English, Yorùbá, Hausa and an entirely **unseen** language, Igbo. (2) **The LETHE
GAP**, a named metric for the token-cost premium a language pays relative to
English. (3) **MOIRAI**, an independent, fully-reproducible minimal implementation
of learned dynamic byte chunking, released with all code, data and configs.

Our headline finding is clear and, we argue, important: at a fixed budget, the
representation that *compresses* best on the training distribution is **not** the
one that *transfers* best to an unseen language. Concretely, standard BPE reaches
the lowest loss on every trained domain (English 2.20 vs 2.70 bits/byte for raw
bytes) but is *worse than raw bytes* on the unseen language Igbo (4.76 vs 4.51).
Our learned chunker MOIRAI avoids the trade-off: it matches BPE-style compression
(5.2 bytes per position) and beats raw bytes on English (2.63), while retaining
raw-byte-grade transfer to Igbo (4.52). This is the African-language instance of
Cartesia's loss-to-loss result, and it has a direct policy consequence for how
African labs should build models: optimize for transfer, not for tokens.

> **Scope and honesty.** Our models are 3.4–5.4M parameters trained on ~25M bytes
> on a single Apple-silicon laptop — orders of magnitude below industrial scale.
> We report *relative* representation effects and *directional* trends, not
> absolute capability, and we release everything so the study is reproducible and
> can be scaled. We do not claim to match H-Net's absolute numbers; we claim to
> have run the transfer question it raises on the languages it left out.

---

## 1. Introduction

The dominant pipeline in language modeling is `text → tokenizer → tokens → model
→ tokens → text`. The tokenizer is trained once, separately, and then frozen.
Almost every modern LLM — GPT, Llama, Claude, Gemini, and the open models African
labs fine-tune — inherits this design. Tokenization is attractive because it
compresses: a token might represent four or five characters, so the expensive
Transformer runs over fewer positions. The vocabulary is a fixed size, so rare
words are composed from sub-units rather than given their own embeddings.

The cost is that segmentation is decided *before* the model learns anything, by
an algorithm (usually byte-pair encoding) that optimizes a proxy — compression of
a training corpus — rather than the thing we care about, which is the model's
ability to generalize. Cartesia's H-Net [Hwang et al., 2026] demonstrated that
this can be replaced by a *learned* segmentation inside the model itself, and
their follow-up [Cartesia, 2026] showed something subtler and more important:
**two models can reach the same validation loss on the training distribution and
still differ by 2–4× in how well that loss transfers to downstream tasks, and the
gap is explained by the input representation.** A byte-level model that looks
"worse" on validation loss can transfer *better*. The loss-to-loss curve, not the
loss curve, is the honest measure of a representation.

That result was established on English and code. It matters most, we argue, for
languages that tokenizers serve badly. Africa has 2,000+ languages [Masakhane,
2020]; Nigeria alone has Yorùbá, Igbo, Hausa and Nigerian Pidgin as major
languages. Under frontier tokenizers these languages are systematically
over-segmented: the same sentence becomes more tokens, which means more compute,
more latency, a smaller effective context window, and — per The Token Tax — worse
accuracy. This is the **LETHE GAP**: what a language pays, in tokens and in
meaning, for not being the language the tokenizer was built for.

PROMETHEUS asks a precise question: **at a fixed training budget, which input
representation transfers best to an African language the model has never seen?**
We answer it with a controlled, reproducible experiment and we name the pieces so
the community can build on them.

### Contributions

1. **A controlled representation study** on four distributions (English, code,
   Yorùbá, Hausa) plus one **unseen** language (Igbo), across three
   representations (byte, BPE, MOIRAI), at matched bytes-seen, multiple seeds.
2. **ANAMNESIS**, a loss-to-loss transfer protocol for African languages, and the
   finding that compression and transfer dissociate.
3. **The LETHE GAP**, a simple, named fairness metric with measured values for
   Nigerian languages.
4. **MOIRAI**, an open, minimal, from-scratch implementation of learned dynamic
   byte chunking for independent study, plus all corpora and configs.

---

## 2. Background and related work

**Tokenization-free and learned-segmentation models.** ByT5 [Xue et al., 2022]
and CANINE [Clark et al., 2022] showed byte/character models are viable.
MEGABYTE [Yu et al., 2023] and SpaceByte [Slagle, 2024] introduced multiscale
byte models, with SpaceByte noting byte-level Transformers need ~10× the FLOPs to
match subword models. Charformer [Tay et al., 2022] learned soft subword
segmentation with gradient-based tokenization. The Byte Latent Transformer
[Pagnoni et al., 2025] set patch boundaries by next-byte *entropy* and matched
Llama-3 at up to 50% fewer inference FLOPs. H-Net [Hwang et al., 2026] made the
segmentation fully learned and differentiable inside a hierarchical U-Net, with a
compression-ratio objective; it matches a token model ~2× its size and reports
~4× data-efficiency gains on weakly-tokenized domains (Chinese, code, DNA).

**Loss-to-loss scaling.** Cartesia [2026] introduced the loss-to-loss law: plot
loss on a pre-training distribution against loss on a downstream distribution;
the slope and offsets depend on the input encoding. Their multipliers (relative
to H-Net) are BPE 1.28× compute / 1.61× loss-to-loss / 2.06× compounded; BPE
without pre-tokenization 1.89×/2.02×/3.82×; pure byte 9.19×/1.05×/9.60×. The
lesson: tokenization buys validation loss but can *cost* transfer; learned
chunking keeps compression *and* transfer. Compute Optimal Tokenization
[Limisiewicz et al., 2026] independently finds the optimal compression rate is
language-dependent — directly relevant to our setting.

**African-language NLP and the token tax.** Masakhane produced the core datasets
[MasakhaNER, 2021; AfriQA, 2023; AfroBench, 2023; IrokoBench, 2024]; Lelapa AI
released InkubaLM, a 0.4B multilingual model for five African languages
[Tonja et al., 2024]. Petrov et al. [2023] showed tokenizers introduce up to 15×
length disparities across languages. The Token Tax [2025] linked fertility to
accuracy; the African Language Tax [2026] quantified per-language premiums
(Yorùbá 1.82×, Igbo 2.12×, Hausa 2.63×). **None of this prior work runs a
loss-to-loss transfer test.** That is the gap PROMETHEUS fills.

---

## 3. The PROMETHEUS framework

We name the program and its parts after Greek myth, each name bound to a
scientific function.

| Name | Role | Why the name |
|---|---|---|
| **PROMETHEUS** | the program | the Titan who brought fire — *learned representation, for everyone* |
| **MOIRAI** | the mechanism | the three Fates who measure, allot, and **cut the thread** — learned chunk boundaries |
| **ANAMNESIS** | the transfer law | Plato's recollection — how learned meaning carries to unseen data |
| **DELPHI** | the benchmark | the oracle — where we ask the truth of a representation |
| **LETHE GAP** | the fairness metric | the river of forgetting — what a language loses under a tokenizer |

### 3.1 MOIRAI — learned dynamic byte chunking

MOIRAI replaces the fixed tokenizer with a small, learned, *causal* boundary
predictor inside the model. For a byte sequence `x_1 … x_T`:

1. A causal convolutional encoder produces a per-byte feature `h_t` (byte `t`
   never sees byte `t+1`).
2. Adjacent features are compared by cosine dissimilarity to produce a boundary
   probability `p_t = ½(1 − cos(q_t, k_{t−1}))`; a boundary is placed when
   `p_t ≥ 0.5`. Byte 1 always begins a chunk.
3. Bytes are grouped into chunks; each chunk becomes one position for the main
   Transformer, represented by the mean of its encoder features.
4. The main (expensive) Transformer runs over *chunks*, not bytes.
5. Each byte is predicted from the latent of the **previous** chunk plus a causal
   local byte context — a construction that is provably causal and leaks no
   future information.

Training minimizes next-byte cross-entropy plus a **compression-ratio penalty**
`L_ratio` that steers the average chunk length toward a target `N` (we use
`N = 4`), following the dynamic-chunking objective [Hwang et al., 2026]:

```
L = L_nextbyte + α · L_ratio,     α = 0.03
L_ratio = N/(N−1) · [ (N−1)·F·G + (1−F)(1−G) ]
```

where `F` is the kept fraction of positions and `G` the mean boundary
probability; `L_ratio` is minimized at `F = G = 1/N`.

### 3.2 ANAMNESIS — the transfer protocol

We train each representation on the *same* byte stream (a 60/40 English/code mix
plus Yorùbá and Hausa) for the *same* number of bytes, then measure bits-per-byte
on held-out English, Yorùbá, Hausa, code, and **Igbo** — a language *absent from
training*. A representation with better ANAMNESIS transfers more of what it
learned to the unseen language at equal cost. This is the loss-to-loss question
applied to African languages.

### 3.3 The LETHE GAP

For a tokenizer `T` and language `ℓ`, let `φ(ℓ) = bytes(ℓ) / tokens_T(ℓ)` be its
compression. The LETHE GAP is

```
Λ(ℓ) = φ(en) / φ(ℓ)      (≥ 1 means ℓ pays more tokens per byte than English)
```

`Λ = 1.82` for Yorùbá means Yorùbá text needs 82% more tokens to carry the same
bytes — 82% more compute, latency and context — for identical meaning.

---

## 4. Experimental setup

**Data.** Fully open: English and Yorùbá/Hausa/Igbo from Wikipedia (CC-BY-SA),
plus source code from our own public repository. Train: en 1.45M, yo 2.19M, ha
0.68M chars, code 0.12M. Held-out eval: en 0.18M, yo 0.40M, ha 0.09M, code
0.01M, and **ig 0.02M (never trained on)**. Train/eval splits are disjoint.

**Representations.** (i) **BYTE** — one position per raw byte. (ii) **BPE** — a
2,048-token byte-level BPE learned on the training mix (HF `tokenizers`).
(iii) **MOIRAI** — as in §3.1, target ratio 4.

**Matched budget.** ~3.4–5.4M parameters each (BYTE 3.36M, BPE 4.28M, MOIRAI
5.43M); identical Transformer depth/width for the main network, optimizer (AdamW,
lr 6e-4, weight decay 0.01, grad-clip 1.0), and bytes seen (batch 16 × context 512
× 3,000 steps ≈ 24.6M bytes per run). Two seeds each.

**Metric.** **Bits per byte (bpb)** — representation-agnostic, so byte, BPE and
MOIRAI are directly comparable (for BPE we sum token NLL in bits and divide by
the bytes those tokens decode to). Lower is better.

**Hardware.** Single Apple-silicon laptop, MPS backend. Total compute: minutes.

---

## 5. Results

*All numbers below are the mean over two seeds, produced by
`code/summarize.py` directly from `results/main.json`. Raw table in
`results/RESULTS_SUMMARY.md`; figures in `figures/`.*

### 5.1 Compression

MOIRAI learns to compress the byte stream: it packs **5.18 bytes** into each
main-network position, versus 1.00 for BYTE and 2.27 for BPE (Table 1, Figure 1).
That is ~5× fewer expensive Transformer steps per byte than the pure byte model,
with the compression *learned and input-dependent* rather than fixed by a
vocabulary.

**Table 1. Model size and compression.**

| Representation | Params | Bytes/position |
|---|---|---|
| BYTE | 3.36M | 1.00 |
| BPE | 4.28M | 2.27 |
| MOIRAI | 5.43M | 5.18 |

### 5.2 The LETHE GAP

Our 2,048-token BPE was trained on English + Yorùbá + Hausa + code, so it serves
those languages reasonably. The revealing case is **Igbo, which the tokenizer
never saw**: it costs **1.34×** the tokens per byte of English, and code costs
**1.37×** (Table 3, Figure 4). This is the LETHE GAP in its purest form — the tax
falls precisely on the distribution the tokenizer was not built for. It
reproduces, in miniature and under our own tokenizer, the direction of the African
Language Tax, and motivates the representation question.

**Table 3. The LETHE GAP (BPE).**

| Language | Bytes/token | Λ (tokens/byte vs English) |
|---|---|---|
| en | 2.55 | 1.00× |
| yo | 2.65 | 0.96× |
| ha | 2.39 | 1.07× |
| code | 1.87 | 1.37× |
| **ig (unseen by tokenizer)** | 1.90 | **1.34×** |

### 5.3 ANAMNESIS — transfer at matched budget

Figure 2 shows bits-per-byte on each eval domain as a function of training bytes
for all three representations. Figure 3 is the loss-to-loss view: at the final
budget, English bpb (x) against unseen-language Igbo bpb (y), one point per
representation. Table 2 gives the final bits-per-byte on every domain.

**Table 2. Final bits/byte (mean ± std over seeds). Lower is better.**

| Representation | en | yo | ha | code | **ig (UNSEEN)** |
|---|---|---|---|---|---|
| BYTE | 2.699 ± .010 | 2.477 | 2.720 | 3.043 | **4.510 ± .070** |
| BPE | **2.196 ± .008** | **2.116** | **2.211** | **1.893** | 4.756 ± .049 |
| MOIRAI | 2.630 ± .011 | 2.416 | 2.631 | 2.819 | **4.516 ± .028** |

The result is a clean **dissociation between compression and transfer**:

- **BPE is best on every domain it was trained to compress** — English (2.20),
  Yorùbá (2.12), Hausa (2.21), code (1.89) — beating BYTE by ~19% bpb on English.
- **But BPE is worst on the unseen language**, Igbo (4.76), *worse than raw bytes*
  (4.51). Its compression advantage does not transfer; it inverts.
- **MOIRAI gets both.** It beats BYTE on English (2.63 vs 2.70) *and* matches
  BYTE's transfer to Igbo (4.52 vs 4.51) — i.e. tokenization-grade efficiency on
  the training distribution **and** byte-grade transfer to a language it never
  saw, at the same time.

This is the African-language instance of Cartesia's loss-to-loss finding, and it
is the PROMETHEUS headline: at a matched budget, the representation that
*compresses* best on the training distribution is **not** the one that *transfers*
best to an unseen language — and a learned chunker can have both.

![Figure 1. Compression: bytes per main-network position by representation.](../figures/fig1_compression.png)

![Figure 2. ANAMNESIS transfer curves: bits/byte on each eval domain vs training bytes.](../figures/fig2_transfer_curve.png)

![Figure 3. ANAMNESIS loss-to-loss: English bpb (x) vs unseen-language Igbo bpb (y). BPE sits top-left (best English, worst Igbo); BYTE and MOIRAI sit bottom-right (better transfer).](../figures/fig3_loss_to_loss.png)

![Figure 4. The LETHE GAP: tokens per byte relative to English, by language.](../figures/fig4_lethe_gap.png)

### 5.4 Interpretation and the PROMETHEUS claim

If compression and transfer dissociate, then an African lab optimizing for
"tokens saved" is optimizing the wrong target. The right target is transfer to
the languages its users actually speak. Learned, byte-rooted representations are
attractive precisely because they are not legislated by an English-centric
vocabulary — they can adapt their segmentation to whatever the input language
demands. PROMETHEUS's position is therefore: **representation should be learned,
not legislated, and it should be judged by transfer, not by tokens.**

---

## 6. Limitations

- **Scale.** ~3.5M params / ~25M bytes is tiny. Effects are directional; absolute
  bpb is far above production models. We make no claim to match H-Net.
- **Data.** Wikipedia + our code is not a pre-training corpus; Igbo eval is small
  (~22K chars) and noisy.
- **One mechanism.** MOIRAI is one instantiation of learned chunking; we do not
  sweep the boundary network, ratio target, or hierarchy depth.
- **No downstream tasks.** We measure bpb, not task accuracy; the Token Tax link
  is cited, not re-measured here.
- **Two seeds.** Enough to see direction, not to claim tight confidence intervals.

We state these plainly because the point of PROMETHEUS is a *credible, open,
reproducible* foundation, not an overclaimed result.

---

## 7. Future work — DELPHI

The natural next step is **DELPHI**, a benchmark that measures representation
quality by *transfer and fairness together*: bits-per-byte and downstream accuracy
on IrokoBench/AfriMMLU-style tasks, per African language, plus the LETHE GAP, at
scales from laptop to cluster. We will scale MOIRAI toward H-Net's regime, add
Nigerian Pidgin and more Nigerian languages, and test whether learned chunking
closes the LETHE GAP in practice, not just in principle.

---

## 8. Why this matters for Africa

Africa is building AI capability from a near-zero compute base — the UNDP
estimates only ~5% of African AI practitioners have access to the compute for
advanced work, and sovereign GPU capacity is only now arriving (NVIDIA × Cassava,
$700M, ~15,000 GPUs across five countries, 2025). In that regime, **efficiency is
not a luxury; it is the whole game.** A representation that transfers more per
byte, and that does not tax African languages, is exactly the kind of leverage a
resource-constrained lab needs. PROMETHEUS is Maximo AI's bet that the most
valuable research a Nigerian lab can do is not to chase frontier scale, but to
make representation *fairer and more efficient* — so that the next billion users,
writing in Yorùbá, Igbo, Hausa and Pidgin, are first-class citizens of the model,
not an afterthought of the tokenizer.

---

## References

See `references.bib`. Key sources: Hwang, Wang & Gu (2026, H-Net, arXiv:2507.07955);
Cartesia (2026, From Tokens to Bytes I & II); Pagnoni et al. (2025, BLT,
arXiv:2412.09871); Petrov et al. (2023, arXiv:2305.15425); The Token Tax (2025,
arXiv:2509.05486); Somide (2026, African Language Tax, arXiv:2606.24460);
Limisiewicz et al. (2026, arXiv:2605.01188).

---

## Appendix A — Reproducing this paper

```
python research/prometheus/code/build_corpus.py --target-mb 2.5   # data
python research/prometheus/code/train.py --config research/prometheus/configs/main.json
python research/prometheus/code/analyze.py --results research/prometheus/results/main.json
```

All corpora are public (Wikipedia CC-BY-SA + our repo). Code is MIT-licensed.
A standalone, reproducible release with code, data, configs, figures and results
is at **https://github.com/maximoai-co/prometheus**.
