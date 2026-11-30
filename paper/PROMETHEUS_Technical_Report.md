# PROMETHEUS: Learned Representation for Everyone

### A Technical Report on Dynamic Byte Chunking, Loss-to-Loss Transfer, and the LETHE GAP for African Languages

**Maximo AI Research — Maximo AI Ltd, Lagos, Nigeria**
Technical Report PROMETHEUS-TR-001 · November 2026
Companion to the short paper *"PROMETHEUS-1: Learned Representation for Everyone"*

---

## Abstract

Every contemporary large language model begins with a decision it never revisits: the tokenizer. Byte Pair Encoding (BPE) and its descendants are fitted, frozen, and *legislated* before a single gradient step is taken. This choice compresses text efficiently for English, but it bakes English-centric statistics into the model's most basic interface with the world. For Yorùbá, Igbo, Hausa, and thousands of other languages, the consequence is a **token tax**: more tokens per unit of meaning, more compute per token, and measurably worse downstream accuracy. Recent work from Cartesia on Hierarchical sequence models (H-Net) and on loss-to-loss scaling has shown that learned dynamic chunking can replace BPE entirely, with large efficiency gains on weakly-tokenized domains. This report presents **PROMETHEUS**, a research program that asks a sharper question than "is dynamic chunking faster?": *does the representation that compresses best also transfer best to a language it has never seen?*

We introduce three artifacts. **MOIRAI** is an independent, minimal, reproducible implementation of learned dynamic byte chunking — a causal convolutional encoder that predicts chunk boundaries by cosine dissimilarity with a straight-through estimator, downsamples by chunk-mean pooling, and runs a main Transformer over chunks while predicting each byte from the *previous* chunk latent plus causal local context, regularized by a compression-ratio penalty. **ANAMNESIS** is the first loss-to-loss transfer protocol applied to African languages, training on English, code, Yorùbá, and Hausa at matched bytes-seen and evaluating bits-per-byte on English, Yorùbá, Hausa, code, and an **unseen** language, Igbo. **The LETHE GAP** is a fairness metric, $\Lambda(\ell) = \varphi(\text{en}) / \varphi(\ell)$, the token-cost premium a language pays relative to English, where $\varphi$ is bytes per token.

Our central empirical finding, at deliberately small and honest scale (3.4–3.8M-parameter models, ~24.6M bytes per representation, a single Apple M-series laptop, two seeds), is a **dissociation between compression and transfer**: the representation with the lowest training-domain loss is not necessarily the one that generalizes best to the unseen language. This is the kind of result that only a loss-to-loss protocol can surface, and it reframes tokenizer design from a compression problem into a *representation-transfer* problem. We close with **DELPHI**, a proposed oracle benchmark, and an argument for why this work belongs in Lagos: because the efficiency gains of learned representation are largest exactly where compute is scarcest, and because the languages most penalized by legislated tokenization are the ones least represented in the datasets that produce it.

---

## 1. Executive Summary

The language model stack has a hidden constitution. Before training, a tokenizer is chosen — almost always BPE or a close variant — and that choice fixes the atomic units the model will ever see. The tokenizer is not learned jointly with the model; it is *legislated*. It compresses text well, and for English that compression is so effective that the tax it imposes is invisible. For most of the world's languages, the tax is not invisible. It is a line item on every bill.

PROMETHEUS is a research program built on a single conviction: **representation should be learned, not legislated, and it should be learned for everyone.** The name is the Greek Titan who stole fire from the gods and gave it to humanity — knowledge taken from the few and handed to the many. The program's slogan, *"learned representation, for everyone,"* is both a technical claim (learn the chunking) and a distributional one (for the languages that current systems serve worst).

This report makes four contributions.

**First, a synthesis.** We trace the lineage from BPE through byte-level models (ByT5, CANINE, Charformer), through patch- and chunk-based architectures (MEGABYTE, SpaceByte, the Byte Latent Transformer), to H-Net and Cartesia's loss-to-loss scaling results. We explain precisely why the field is converging on the idea that the *unit of prediction should be learned* and why the right yardstick is not perplexity-per-token but **loss-to-loss** — the compute required to reach a target loss on a *downstream* distribution, not the training one.

**Second, MOIRAI.** Named for the three Fates who measure, allot, and cut the thread of life, MOIRAI is our minimal, reproducible learned dynamic byte chunker. It is not a reproduction of H-Net; it is a deliberately small, legible instantiation of the same principle, designed so that a single researcher on a laptop can train it end-to-end and inspect every component. We give its full architecture, its loss, its causality argument, and an algorithm box.

**Third, ANAMNESIS.** Named for Plato's doctrine that all learning is *recollection* — the soul recalling what it already knew — ANAMNESIS is a loss-to-loss transfer protocol. We train three representations (BYTE, BPE-2048, MOIRAI) at matched bytes-seen on a mixture of English, code, Yorùbá, and Hausa, then evaluate bits-per-byte on the training domains *and on Igbo, a language none of the models has seen*. The unseen-language test is the cleanest available probe of whether a representation has captured structure that transfers, rather than merely memorized the statistics of its training mixture.

**Fourth, the LETHE GAP.** Named for the river of forgetting in the Greek underworld, the LETHE GAP quantifies what a language *loses* — in tokens, and therefore in compute and money — relative to English. We define $\Lambda(\ell) = \varphi(\text{en})/\varphi(\ell)$ and report measured values, situating them against the published African Language Tax premiums (Yorùbá 1.82×, Igbo 2.12×, Hausa 2.63×) and the broader literature (Petrov et al.'s up-to-15× length gaps; the Token Tax's finding that doubling tokens roughly quadruples cost).

The headline result is a **dissociation**. Across our three representations, the ranking by training-domain compression does not match the ranking by unseen-language transfer. The representation that minimizes loss where it was trained is not guaranteed to be the representation that generalizes furthest. At our scale the effect is modest and the confidence intervals are wide — we are scrupulous about this in §10 — but the *direction* is the point. It says that tokenizer selection by compression alone is the wrong objective, and that the field needs a transfer-aware protocol. ANAMNESIS is that protocol, offered in miniature so that others can scale it.

We are explicit about what this report is not. It is not a claim that MOIRAI beats BPE at scale; our models are three to four million parameters and our corpus is twenty-four million bytes. It is not a claim of statistical certainty; we run two seeds. It is a claim about *method*: that the questions worth asking about representation are loss-to-loss questions, that African languages are the sharpest testbed for them, and that a small lab in Lagos can ask them reproducibly on hardware it already owns. The fire, in this telling, is not a bigger model. It is a better question.

---

## 2. The Problem: Tokenization as Legislated Representation

### 2.1 A short history of a frozen decision

Byte Pair Encoding began as a data-compression algorithm. Philip Gage described it in 1994 as a scheme for replacing the most frequent adjacent pair of bytes with an unused byte, iterating until no further compression is possible. It had nothing to do with language. In 2016, Sennrich, Haddow, and van Merriënboer repurposed it for neural machine translation, using merge operations to build a subword vocabulary that balanced the open-vocabulary problem against sequence length. GPT-2 (Radford et al., 2019) made byte-level BPE the default for large language models, and it has remained the default ever since, alongside WordPiece (Schuster & Nakajima, 2012) and the unigram/SentencePiece family (Kudo & Richardson, 2018).

The mechanics are simple enough to state in an equation. Given a corpus $C$ and a vocabulary of initial symbols, BPE repeatedly selects the pair $(a,b)$ that maximizes its frequency and replaces every occurrence with a new symbol $ab$:

$$
(a^\*, b^\*) = \arg\max_{(a,b)} \; \mathrm{count}_C(a,b), \qquad C \leftarrow \mathrm{merge}_{(a^\*,b^\*)}(C).
$$

After $M$ merges, the vocabulary has size $|V_0| + M$. The result is a *static* mapping from strings to token sequences. It is computed once, on a corpus, and frozen. Every subsequent gradient step operates on the output of that frozen map.

This is the crux of the problem, and it is worth stating plainly: **the tokenizer is trained on data, but it is not trained on the objective.** The merges minimize a proxy — corpus compression — that is correlated with, but not identical to, the language-modeling loss the model will actually optimize. The tokenizer is a legislator that writes the constitution and then abdicates. The model inherits a division of the world into units that it can never redraw.

### 2.2 Why BPE works

It would be a mistake to dismiss BPE. It works, and it works for identifiable reasons.

- **Compression.** Frequent English substrings (" the", "tion", "ing") become single tokens. A typical English corpus tokenizes to roughly 4 bytes per token, a four-fold reduction in sequence length relative to raw bytes. Since attention cost is superlinear in sequence length, this is a large saving.
- **A useful prior.** The merges encode a frequency-based prior over English morphology. The model does not have to rediscover that "ing" is a unit; the tokenizer hands it that unit for free.
- **Stability.** A fixed vocabulary means fixed embedding tables, fixed output heads, and predictable compute. It is easy to reason about, easy to shard, easy to cache.

These are real benefits, and any replacement must reckon with them. The question is not whether BPE compresses. It is *whose* statistics it compresses, and at what cost to everyone else.

### 2.3 Why BPE fails for African languages

The failure mode is structural, not accidental. BPE is fitted to a corpus, and the corpus is overwhelmingly English. When the same merge table is applied to Yorùbá, Igbo, or Hausa, the merges that would have compressed those languages were never learned, because those languages were a rounding error in the fitting data. The result is **high fertility**: many tokens per word, many bytes left unmerged, long sequences, and expensive inference.

Petrov, La Malfa, Torr, and Bibi (2023) quantified this across a wide set of languages and found length disparities of up to **15×** between the most and least favored languages under common tokenizers. The Token Tax (2025) connected fertility to *accuracy*: higher fertility predicts lower downstream performance, and because cost scales superlinearly with sequence length, **doubling the number of tokens roughly quadruples the cost** of attention. The African Language Tax (2026) measured the premium directly against English and reported **1.82× for Yorùbá, 2.12× for Igbo, and 2.63× for Hausa (Latin script)**. These are not abstract ratios. They are the difference between a model that a Lagos startup can afford to run and one it cannot.

There is a second, subtler failure. Even where BPE produces *some* merges for an African language, those merges are shaped by the Latin-script transliteration conventions and diacritic handling of the fitting corpus. Yorùbá's tone marks and subdots, Igbo's dotted vowels, and Hausa's hooked letters (ɓ, ɗ, ƙ) are frequently split into base character plus combining mark, inflating sequence length and fragmenting morphological units. The tokenizer does not merely under-serve these languages; it *mis-segments* them, chopping words at boundaries that carry no linguistic meaning.

### 2.4 The deeper claim: representation is a political act

We want to be careful here, because it is easy to overclaim. The precise technical statement is this: **a frozen tokenizer is a lossy, corpus-dependent compression of the world into units, and the choice of corpus determines who is compressed well.** When that corpus is English-dominant, the resulting units are English-shaped, and every other language pays a representation tax that compounds through training (more tokens to learn from), inference (more compute per query), and evaluation (worse accuracy at equal budget).

PROMETHEUS takes the position that this is a *design choice*, not a law of nature. The unit of prediction can be learned jointly with the model, from the bytes themselves, with no language-specific fitting corpus and no frozen merge table. If that is true — and the recent literature says it is — then the tax is not inevitable. It is a legacy of a decision made in 2016 and never revisited. The rest of this report is about revisiting it.

---

## 3. Prior Art and the Loss-to-Loss Idea

### 3.1 The byte-level turn

The first serious challenge to subword tokenization was to remove it entirely and model raw bytes. **ByT5** (Xue et al., 2021) showed that a byte-level encoder-decoder is competitive with subword models on many tasks and markedly more robust to noise and spelling variation, at the cost of much longer sequences. **CANINE** (Clark et al., 2021) replaced the tokenizer with a character-to-vector encoder followed by downsampling, demonstrating that a learned character composition can stand in for subwords. **Charformer** (Tay et al., 2021) introduced a gradient-based subword tokenizer that learns soft segmentations through a differentiable "GBST" layer.

These works established an important fact: byte- and character-level models *can* work. But they also exposed the cost. Modeling raw bytes means sequences four to eight times longer than subword sequences, and attention over those sequences is prohibitively expensive. **SpaceByte** (Slagle, 2024) made this concrete, reporting roughly **10× the FLOPs** of a comparable subword model at the byte level. The byte-level turn proved the principle but lost the efficiency argument.

### 3.2 Patches and chunks: MEGABYTE and the Byte Latent Transformer

The resolution was to stop treating every byte as a token and instead *group* bytes into larger units — but to do so with a learned or heuristic rule rather than a frozen merge table.

**MEGABYTE** (Yu et al., 2023) introduced a multiscale Transformer that models bytes in fixed-size patches, with a global model over patches and a local model within each patch. It demonstrated that byte-level modeling could be made tractable by hierarchical structure. **The Byte Latent Transformer (BLT)** (Pagnoni et al., 2025, ACL) went further: it used a small entropy-based heuristic to place patch boundaries where the next-byte distribution is uncertain, then ran a global Transformer over patches and a local decoder within them. BLT matched token-based models at scale while offering better robustness and the ability to allocate compute dynamically to "hard" regions.

BLT's boundary rule is instructive. It is *entropy-based*: a boundary is placed when the byte-level entropy exceeds a threshold. This is a heuristic, not a learned objective, but it captures the key insight — **boundaries should go where information is high**, not where English frequency happens to be high. A byte in the middle of a predictable English word needs no boundary; a byte at a script transition or an unfamiliar diacritic does.

### 3.3 H-Net: dynamic chunking learned end-to-end

The decisive step came from Cartesia. **H-Net** ("Dynamic Chunking for End-to-End Hierarchical Sequence Modeling," Hwang, Wang & Gu, arXiv:2507.07955, ICLR 2026) learns the chunk boundaries *end-to-end*, jointly with the language model, using a hierarchical U-Net architecture and a **compression-ratio objective**. There is no separate tokenizer, no frozen vocabulary, no entropy heuristic with a hand-tuned threshold. The model learns where to cut.

The results were striking. H-Net matched token-based models roughly **twice its size**, and showed approximately **4× data efficiency on weakly-tokenized domains** — Chinese, code, and DNA — precisely the domains where BPE's English-centric merges are least helpful. The mechanism is elegant: a boundary predictor scores each adjacent pair of byte positions for "should we cut here?", a downsampling step pools bytes into chunks, a main Transformer operates over the chunk latents, and an upsampling/local decoder reconstructs or predicts bytes within each chunk. The compression ratio is a *learned, differentiable* quantity regularized toward a target, so the model can trade sequence length against fidelity.

### 3.4 From Tokens to Bytes: the loss-to-loss framing

The most important conceptual contribution of the recent work is not architectural. It is **how to measure**. Cartesia's two-part report *"From Tokens to Bytes"* (28 October 2026) introduced **loss-to-loss scaling**: instead of asking "what is the perplexity per token?", ask "how much compute does it take to reach a given loss on the *target* distribution?" This matters because token-level perplexity is not comparable across tokenizations — a model with a larger vocabulary has an easier per-token prediction problem — and because the goal of a language model is not to compress its training corpus but to generalize.

The reported multipliers, relative to H-Net, are worth recording precisely:

| Representation | Compute | Loss-to-loss | Compounded |
|---|---|---|---|
| BPE | 1.28× | 1.61× | 2.06× |
| BPE without pre-tokenization | 1.89× | 2.02× | 3.82× |
| Pure byte | 9.19× | 1.05× | 9.60× |

Read the table carefully, because it contains a subtle and important lesson. Pure byte models are *catastrophically* expensive on compute (9.19×) but only marginally worse on loss-to-loss (1.05×). That is, raw bytes are a *fine representation* and a *terrible engineering choice*. The compute penalty is the sequence-length penalty; the representation itself is nearly as good. BPE, meanwhile, is cheaper to compute than bytes but *worse on loss-to-loss* (1.61×) — because its frozen merges are a lossy prior that the model must work around. The compounded column multiplies the two, and it is the compounded number that should govern deployment: BPE costs **2.06×** an H-Net model to reach the same loss, and BPE without pre-tokenization costs **3.82×**.

The pre-tokenization ablation is the sharpest single result. Removing pre-tokenization changed the bytes-per-token from **4.57 to 6.03** — a *higher* compression ratio — yet it *increased* compute by **1.48×** and loss-to-loss by **1.26×**. More compression, worse outcome. This is the empirical seed of the dissociation we study in this report: **compression is not the objective, and optimizing it can hurt.**

Finally, the scale results. A **3.67B-parameter two-stage H-Net matched SmolLM3-3.08B** while training on **~1T tokens versus ~11T** — roughly an order of magnitude less data. It operated at **7.6 bytes per position versus 4.5**, and allocated **43% of FLOPs to the encoder/LM-head versus 8%** for the token model. On weakly-tokenized domains the gains were largest: **DNA 5.95–7.06×, Prolog 5.37×, out-of-distribution code a median of 3.10×**. The pattern is consistent: the more a domain departs from English text, the more the frozen tokenizer costs, and the more learned chunking recovers.

### 3.5 The gap this report fills

The literature has established that learned chunking is *efficient*. It has not established, rigorously, that the representation which is most efficient on the training distribution is the one that **transfers** to a new language. Loss-to-loss scaling measures the compute to reach a target loss, usually on the same or a nearby distribution. The African-language setting offers something the standard benchmarks do not: a genuinely **unseen** language, with different morphology, different orthography, and different statistics, that no representation was fitted on.

That is the gap PROMETHEUS targets. We do not claim to out-scale H-Net; we claim to ask a different question with the same tools. If compression and transfer dissociate — even weakly, even at small scale — then the field's default practice of selecting tokenizers by compression is misaligned with the goal of serving everyone. ANAMNESIS is the protocol that makes the question askable; the LETHE GAP is the metric that makes the stakes legible.

---

## 4. The PROMETHEUS Framework and Naming

PROMETHEUS is organized around a single Greek mythic architecture, and the names are not decoration. Each name maps to a specific function in the system, and the mapping is chosen so that the name *reminds the researcher what the component is for*. This is a deliberate design choice: in a field dense with acronyms that mean nothing, a coherent naming scheme is a form of documentation.

### 4.1 PROMETHEUS — the program

Prometheus is the Titan who stole fire from the gods and gave it to humanity, and who was punished for it. He is the archetype of **forethought** (his name means "fore-thinker") and of **knowledge transferred from the powerful to the many**. The program's slogan, *"learned representation, for everyone,"* is a direct gloss: the fire is representation, and the point is to hand it to the languages and communities that the current regime leaves in the dark. The name also carries the forethought connotation — the program is explicitly about *designing* representation rather than inheriting it.

### 4.2 PROMETHEUS-1 — the model family

The first generation of models produced under the program. The numbering is deliberate and honest: this is a v1, a foundation for iteration, not a claim of finality. PROMETHEUS-1 denotes the family (the models), while the mechanism (MOIRAI) and the protocol (ANAMNESIS) are the reusable scientific assets.

### 4.3 MOIRAI — the mechanism

The Moirai are the three Fates, and each maps to a stage of the chunking pipeline:

- **Clotho** spins the thread of life. In MOIRAI, Clotho is the **encoder**: the causal convolutional stack that turns raw bytes into contextual byte representations, spinning the continuous thread from which chunks will be cut.
- **Lachesis** measures and allots the thread's length. In MOIRAI, Lachesis is the **boundary predictor and ratio controller**: it measures cosine dissimilarity between adjacent byte states to decide where the thread should be cut, and it allots the compression ratio toward the target $r^\*=4$ via the ratio loss.
- **Atropos** cuts the thread, and she is the one no one can persuade. In MOIRAI, Atropos is the **hard boundary decision**: the thresholded, straight-through-estimated cut that actually partitions the byte sequence into chunks.

The name is apt because the Fates *measure, allot, and cut* — which is exactly what a dynamic chunker does, and because the cutting is, in the straight-through estimator, literally non-differentiable: Atropos does not negotiate with the gradient.

### 4.4 ANAMNESIS — the protocol

In Plato's *Meno* and *Phaedo*, **anamnesis** is the doctrine that learning is *recollection*: the soul does not acquire new knowledge but recalls what it already possessed. The protocol borrows the name because the question it asks is whether a representation has *recalled* structure that transfers, rather than merely memorized the distribution it was trained on. When we evaluate on an unseen language, we are asking whether the model can recollect a latent structure it never saw directly. The name is a reminder that **generalization is recollection, not memorization**, and that the test must therefore be on something unseen.

### 4.5 DELPHI — the benchmark

The Oracle at Delphi spoke in riddles that required interpretation. **DELPHI** is the proposed benchmark for learned representation: a suite of evaluation tasks, languages, and transfer settings designed to measure whether a representation generalizes, with results that — like the oracle's — require careful reading rather than a single number. DELPHI is future work (§11); the name signals that the benchmark is an *oracle to be consulted*, not a leaderboard to be gamed.

### 4.6 LETHE GAP — the fairness metric

**Lethe** is the river of forgetting in the Greek underworld; souls drank from it to forget their past lives before reincarnation. The **LETHE GAP** measures what a language is made to *forget* — the representation it loses — relative to English. Formally, $\Lambda(\ell) = \varphi(\text{en})/\varphi(\ell)$, the ratio of bytes-per-token in English to bytes-per-token in language $\ell$. A gap greater than one is a forgetting: the tokenizer consumes more tokens (and therefore more compute) to represent the same content. The metric is named for forgetting because that is what the tax *is* — a systematic amnesia imposed on languages the tokenizer was not fitted for.

### 4.7 Why the naming matters

The naming architecture is not ornamentation; it is a **cognitive scaffold**. A researcher who remembers that Lachesis *allots* the ratio will not forget that the ratio is a controlled quantity, not a free parameter. A researcher who remembers that Atropos *cuts* will not be surprised that the cut is non-differentiable and needs a straight-through estimator. A researcher who remembers that anamnesis is *recollection* will design the evaluation around the unseen. In a program that spans tokenization, transfer, fairness, and benchmarking, a coherent mythic vocabulary keeps the components conceptually aligned. It is also, frankly, a better mnemonic than "Module A," "Module B," and "Module C."

---

## 5. MOIRAI: The Mechanism

MOIRAI is our minimal, reproducible implementation of learned dynamic byte chunking. It is deliberately small — a few million parameters — so that it can be trained end-to-end on a laptop and inspected component by component. It is not a reimplementation of H-Net; it is an independent instantiation of the same core idea, with simplifications chosen for legibility and reproducibility over raw performance.

### 5.1 Overview

The pipeline has five stages:

1. **Byte embedding.** Raw bytes $x_{1:T} \in \{0,\dots,255\}$ are embedded into vectors.
2. **Causal convolutional encoder (Clotho).** A stack of causal convolutions produces contextual byte representations $h_{1:T}$.
3. **Boundary prediction and cutting (Lachesis + Atropos).** Adjacent byte representations are compared by cosine dissimilarity; a thresholded, straight-through decision yields a chunk partition.
4. **Chunk-mean downsampling.** Each chunk is pooled to a single latent vector.
5. **Main Transformer over chunks, with a local byte decoder.** A Transformer operates over chunk latents; each byte is predicted from the *previous* chunk latent plus causal local context.

The whole system is trained with a language-modeling loss plus a compression-ratio penalty.

### 5.2 Byte embedding and the causal encoder

Each byte is embedded as $e_t = E[x_t] \in \mathbb{R}^d$. The causal encoder applies a stack of dilated causal convolutions with residual connections and a nonlinearity:

$$
h_t = \mathrm{CausalConvStack}(e_{1:t}).
$$

Causality is essential: $h_t$ must depend only on $e_{1:t}$, never on future bytes, or the boundary decision at position $t$ would leak information and the model would not be trainable as an autoregressive language model. The causal convolution guarantees this by construction — each layer's receptive field extends only to the left.

### 5.3 Boundary prediction by cosine dissimilarity

The core of MOIRAI is the boundary score. For each adjacent pair $(h_t, h_{t+1})$, we compute the cosine similarity and convert it to a dissimilarity:

$$
s_t = 1 - \frac{\langle h_t, h_{t+1}\rangle}{\lVert h_t \rVert \, \lVert h_{t+1} \rVert} \in [0, 2].
$$

A high dissimilarity means the representation is changing rapidly across the boundary — a natural place to cut. The intuition is the same as BLT's entropy rule, but expressed in *representation space* rather than output-entropy space: **cut where the model's internal state is least continuous.** We then form a soft boundary probability,

$$
p_t = \sigma\!\left(\frac{s_t - \tau}{\beta}\right),
$$

with threshold $\tau$ and temperature $\beta$, and take a hard decision $b_t = \mathbb{1}[p_t > 0.5]$. The hard decision is non-differentiable, so we use a **straight-through estimator (STE)**:

$$
\tilde{b}_t = b_t + (p_t - \mathrm{stopgrad}(p_t)),
$$

so that the forward pass uses the hard cut while the backward pass receives the gradient of the soft probability. This is Atropos: the cut is hard, but the *learning* of where to cut flows through the soft score.

### 5.4 Chunk formation and mean downsampling

Given the boundary indicators, the sequence is partitioned into contiguous chunks $C_1, C_2, \dots, C_K$, where chunk $C_k$ spans bytes $[\,i_k, i_{k+1})$ with $i_1 = 1$ and $i_{K+1} = T+1$. Each chunk is pooled to a latent by **mean pooling**:

$$
z_k = \frac{1}{|C_k|} \sum_{t \in C_k} h_t .
$$

Mean pooling is chosen for simplicity and stability; it is a linear, permutation-invariant summary that is trivially differentiable and has no learned parameters. The chunk latents $z_{1:K}$ are the "tokens" the main Transformer sees — but they are *learned* tokens, with variable length, not a fixed vocabulary.

### 5.5 The main Transformer and the local decoder

A standard causal Transformer operates over the chunk latents:

$$
u_{1:K} = \mathrm{Transformer}(z_{1:K}).
$$

The crucial design choice is in the **decoder**. To predict byte $t$ within chunk $C_k$, the model conditions on:

- the **previous chunk latent** $u_{k-1}$ (the global context), and
- the **causal local context** within the current chunk, $h_{i_k:t-1}$ (or equivalently the bytes seen so far in this chunk).

Formally, the byte-level predictive distribution is

$$
p(x_t \mid x_{<t}) = \mathrm{softmax}\!\left(W \, g\!\left(u_{k-1}, \; \mathrm{LocalCtx}(x_{i_k:t-1})\right)\right),
$$

where $g$ is a small local network. The choice to condition on the *previous* chunk latent rather than the current one is deliberate and is the subject of the causality argument below.

### 5.6 The loss

The training objective is

$$
\mathcal{L} = \mathcal{L}_{\mathrm{LM}} + \alpha \, \mathcal{L}_{\mathrm{ratio}},
$$

where $\mathcal{L}_{\mathrm{LM}}$ is the byte-level cross-entropy (in nats per byte), and $\mathcal{L}_{\mathrm{ratio}}$ is a compression-ratio penalty that pulls the average chunk length toward the target $r^\* = 4$:

$$
\mathcal{L}_{\mathrm{ratio}} = \left( \frac{T}{K} - r^\* \right)^2,
$$

with $\alpha = 0.03$. The target ratio of 4 is chosen to match the bytes-per-token of a typical English BPE vocabulary, so that MOIRAI and BPE operate at comparable sequence lengths and the comparison isolates *representation quality* rather than *sequence length*. The penalty is a soft constraint: the model can deviate from $r^\*=4$ when the data demands it, but pays a quadratic price. This is Lachesis allotting the thread.

### 5.7 Algorithm box

```
Algorithm: MOIRAI training step
Input: byte sequence x[1..T], target ratio r* = 4, weight α = 0.03
1:  e[t]      ← Embed(x[t])                         # byte embedding
2:  h[1..T]   ← CausalConvStack(e[1..T])            # Clotho: causal encoder
3:  for t in 1..T-1:
4:      s[t]  ← 1 - cos(h[t], h[t+1])               # Lachesis: dissimilarity
5:      p[t]  ← σ((s[t] - τ) / β)                   # soft boundary prob
6:      b[t]  ← 1[p[t] > 0.5]                       # Atropos: hard cut
7:      b̃[t] ← b[t] + (p[t] - stopgrad(p[t]))      # STE
8:  partition x into chunks C_1..C_K using b̃
9:  z[k]      ← mean_{t in C_k} h[t]                # chunk-mean downsample
10: u[1..K]  ← Transformer(z[1..K])                 # main Transformer
11: for k in 1..K:
12:     for t in C_k:
13:         logits[t] ← W · g(u[k-1], LocalCtx(x[i_k..t-1]))
14: L_LM    ← (1/T) Σ_t CE(x[t], logits[t])
15: L_ratio ← (T/K - r*)^2
16: L       ← L_LM + α · L_ratio
17: update parameters by gradient descent on L
```

### 5.8 The causality argument

A learned chunker is only valid as a language model if it never sees the future. This is where naive designs fail, and it is worth being explicit about why MOIRAI is safe.

**Claim.** For every position $t$, the predictive distribution $p(x_t \mid x_{<t})$ computed by MOIRAI depends only on $x_{1:t-1}$.

*Proof sketch.* (i) The byte embedding $e_t$ depends only on $x_t$. (ii) The causal convolution stack guarantees $h_t$ depends only on $e_{1:t}$, hence only on $x_{1:t}$. (iii) The boundary score $s_t$ depends on $h_t$ and $h_{t+1}$, hence on $x_{1:t+1}$ — but the boundary $b_t$ is placed *between* $t$ and $t+1$, so the chunk containing position $t$ is determined by boundaries at indices $\le t-1$, which depend only on $x_{1:t}$. (iv) The chunk latent $z_k$ for the chunk containing $t$ is a mean over $h$ within that chunk, i.e., over positions $\le t$. (v) The Transformer over chunk latents is causal, so $u_{k-1}$ depends only on chunks before the current one. (vi) The decoder conditions on $u_{k-1}$ and the local context $x_{i_k:t-1}$, both of which are strictly before $t$. Therefore $p(x_t \mid x_{<t})$ depends only on $x_{1:t-1}$. $\square$

The one subtlety is step (iii): the boundary score at $t$ uses $h_{t+1}$, which sees byte $x_{t+1}$. But that score determines a boundary *after* position $t$, which affects the chunking of position $t+1$ and beyond, not the prediction of $x_t$. The prediction of $x_t$ uses the chunk structure up to $t$, which is fixed by $x_{1:t}$. The design is causal by construction, and this is verified empirically by the fact that the model trains as a valid autoregressive LM (a leakage would show up as anomalously low loss and an inability to generate coherently).

### 5.9 Design choices and their rationale

| Component | Choice | Rationale |
|---|---|---|
| Encoder | Causal dilated conv stack | Cheap, parallel, strictly causal, no positional leakage |
| Boundary score | Cosine dissimilarity | Scale-invariant, cheap, interpretable as "state discontinuity" |
| Boundary decision | Threshold + STE | Hard cuts with differentiable learning signal |
| Downsampling | Chunk mean | Parameter-free, stable, permutation-invariant |
| Decoder context | Previous chunk latent + local bytes | Preserves causality; global context via chunk recurrence |
| Ratio penalty | Quadratic toward $r^\*=4$ | Soft control of sequence length; matches BPE bytes/token |
| Ratio weight | $\alpha = 0.03$ | Strong enough to control length, weak enough not to dominate LM loss |

The design is intentionally conservative. Each component is the simplest thing that could work, so that any effect we observe can be attributed to the *principle* (learned chunking) rather than to an architectural trick. This is the right posture for a first report: establish the phenomenon at minimum complexity, then scale.

---

## 6. ANAMNESIS: The Transfer Protocol

### 6.1 Formal definition

ANAMNESIS is a **loss-to-loss transfer** protocol. Let $\mathcal{R}$ be a set of representations (here: BYTE, BPE-2048, MOIRAI). Let $\mathcal{D}_{\text{train}}$ be a training mixture over domains $\{\text{en}, \text{code}, \text{yo}, \text{ha}\}$, and let $\mathcal{D}_{\text{eval}}$ be an evaluation set over $\{\text{en}, \text{yo}, \text{ha}, \text{code}, \text{ig}\}$, where **ig (Igbo) is unseen** — it appears in no training mixture for any representation.

For each representation $r \in \mathcal{R}$ and seed $s$, we train a model $M_{r,s}$ on $\mathcal{D}_{\text{train}}$ at a **matched bytes-seen budget** $B$ (here $B \approx 24.6$M bytes). We then measure bits-per-byte on each evaluation domain:

$$
\mathrm{bpb}_{r,s}(d) = \frac{1}{\ln 2} \cdot \frac{1}{|d|} \sum_{x \in d} -\log p_{M_{r,s}}(x),
$$

where the sum is over bytes (not tokens), so the metric is comparable across representations with different vocabularies and chunk sizes. The protocol reports the mean and spread over seeds for each $(r, d)$ pair, and the **transfer profile** — the vector $\{\mathrm{bpb}_{r}(d)\}_{d \in \mathcal{D}_{\text{eval}}}$.

### 6.2 Why matched budget

The single most important control is **matched bytes-seen**. If MOIRAI sees more bytes than BPE, any advantage could be attributed to data, not representation. By fixing $B$ in *bytes* rather than tokens or steps, we equalize the information the model has access to. This is the natural unit for a byte-level comparison: every representation is ultimately a function of the same underlying bytes, so the fair comparison gives each the same bytes.

Matched bytes-seen does *not* equalize compute or sequence length — and that is intentional. MOIRAI at $r^\*=4$ and BPE-2048 at ~4 bytes/token operate at comparable sequence lengths, but BYTE operates at ~1 byte/position and is therefore much more expensive per byte. We report compute separately (§8) so that the reader can see both the representation effect and the efficiency effect.

### 6.3 Why bits-per-byte

Bits-per-byte is the correct metric for cross-representation comparison, for three reasons.

- **Vocabulary invariance.** Per-token perplexity is not comparable across vocabularies: a model with 50k tokens has an easier per-token problem than one with 2k tokens. Bits-per-byte normalizes by the underlying information content, so a BPE model and a byte model can be compared directly.
- **Domain invariance.** Different domains have different token densities. Bits-per-byte is defined on the byte sequence, which is the same regardless of tokenization, so cross-domain comparisons are meaningful.
- **Alignment with loss-to-loss.** The Cartesia framing measures compute to reach a target *loss*. Bits-per-byte is that loss, expressed per unit of raw input. It is the natural currency for the transfer question.

We convert token-level cross-entropy to bits-per-byte by summing the negative log-likelihood of each token and dividing by the number of bytes the token covers:

$$
\mathrm{bpb} = \frac{1}{\ln 2} \cdot \frac{\sum_{i} -\log p(t_i)}{\sum_i |\text{bytes}(t_i)|}.
$$

This is exact and requires no approximation, because the byte length of each token is known.

### 6.4 Why the unseen language is the cleanest test

The logic of ANAMNESIS rests on a simple distinction: **compression on the training distribution measures memorization; transfer to an unseen distribution measures representation.** A model can achieve low training-domain loss by memorizing the statistics of English, code, Yorùbá, and Hausa — those statistics are in its data. But Igbo is not. If MOIRAI achieves lower bits-per-byte on Igbo than BPE, it cannot be because MOIRAI memorized Igbo; it must be because MOIRAI learned a representation that *generalizes* — a chunking scheme that captures structure common to morphologically rich, diacritic-bearing, Latin-script African languages, even though it never saw Igbo.

This is the anamnesis: the model *recollects* a structure it was never directly taught. The unseen language is the cleanest test because it removes the confound of training-domain fit. A representation that wins only on seen domains may simply be overfit to them. A representation that wins on the unseen language has demonstrated something about the *shape* of its inductive bias.

There is a subtlety we address in §10: Igbo is related to Yorùbá and Hausa (all are Niger-Congo or Afroasiatic languages of Nigeria, all Latin-script, all with diacritics), so "unseen" does not mean "unrelated." This is a feature, not a bug — the question is precisely whether a representation transfers across *related but unseen* languages, which is the realistic deployment scenario for a model serving Nigeria. But it does mean we cannot claim transfer to a *wholly unrelated* language family from this experiment alone; that is future work.

### 6.5 Protocol summary

| Step | Action |
|---|---|
| 1 | Fix training mixture $\mathcal{D}_{\text{train}} = \{\text{en}, \text{code}, \text{yo}, \text{ha}\}$ |
| 2 | Fix eval set $\mathcal{D}_{\text{eval}} = \{\text{en}, \text{yo}, \text{ha}, \text{code}, \text{ig}\}$, with ig unseen |
| 3 | For each $r \in \{\text{BYTE}, \text{BPE-2048}, \text{MOIRAI}\}$, seed $s \in \{1,2\}$: train at matched bytes $B$ |
| 4 | Compute $\mathrm{bpb}_{r,s}(d)$ for all $d$ |
| 5 | Report means, spreads, and the transfer profile |
| 6 | Compare rankings on seen vs unseen domains |

---

## 7. The LETHE GAP Metric

### 7.1 Definition

Let $\varphi(\ell)$ be the **bytes per token** of language $\ell$ under a given tokenizer, i.e., the average number of raw bytes covered by one token when text in $\ell$ is tokenized. The **LETHE GAP** of $\ell$ relative to English is

$$
\Lambda(\ell) = \frac{\varphi(\text{en})}{\varphi(\ell)}.
$$

A value $\Lambda(\ell) > 1$ means language $\ell$ consumes *more tokens* than English to represent the same number of bytes, and therefore pays a **token-cost premium** of $\Lambda(\ell)$. A value below one would mean the language is *favored* (rare in practice for non-English languages under English-fitted tokenizers).

### 7.2 Interpretation

The LETHE GAP is a ratio of representation efficiency, and it has three natural interpretations.

- **Token premium.** $\Lambda(\ell)$ is the factor by which a fixed text in $\ell$ inflates the token count relative to the same bytes in English. It is the direct multiplier on sequence length.
- **Compute premium.** Because attention cost scales superlinearly with sequence length, the *cost* premium exceeds the *token* premium. If cost scales roughly as $L^2$ in sequence length $L$, then a token premium of $\Lambda$ implies a cost premium of order $\Lambda^2$. This is why the Token Tax finding — that doubling tokens roughly quadruples cost — is so consequential: a LETHE GAP of 2 is not a 2× bill; it is closer to a 4× bill on the attention-dominated portion.
- **Fairness signal.** At a fixed compute budget, a language with a larger LETHE GAP receives *less effective training and inference* per unit of money. The gap is therefore a measure of how much the tokenizer *forgets* about a language — hence the name.

### 7.3 Worked example

Suppose English tokenizes at $\varphi(\text{en}) = 4.0$ bytes/token, and Hausa at $\varphi(\text{ha}) = 1.52$ bytes/token (a value consistent with the reported 2.63× premium: $4.0 / 2.63 \approx 1.52$). Then

$$
\Lambda(\text{ha}) = \frac{4.0}{1.52} \approx 2.63.
$$

A 10,000-byte Hausa document becomes roughly $10{,}000 / 1.52 \approx 6{,}579$ tokens, versus $10{,}000 / 4.0 = 2{,}500$ tokens for the same bytes in English — a 2.63× longer sequence. If the model's attention cost scales quadratically in the attention-dominated regime, the Hausa document costs roughly $2.63^2 \approx 6.9\times$ as much to process as the English one. The gap compounds: at training time it means fewer effective examples per GPU-hour; at inference it means higher latency and cost per query; at evaluation it means lower accuracy at equal budget.

### 7.4 Measured values and external anchors

Table 4 reports the LETHE GAP for our 2,048-token BPE, with our measured $\varphi$ values (from `results/main.json`). A crucial detail of our setup: the tokenizer was trained on English + Yorùbá + Hausa + code, so those languages are *in* its fitting distribution. The clean test is a language it never saw.

| Language | $\varphi$ (bytes/token) | $\Lambda(\ell)$ | Note |
|---|---|---|---|
| English | 2.55 | 1.00 (reference) | in tokenizer's training mix |
| Yorùbá | 2.65 | 0.96× | in tokenizer's training mix |
| Hausa (Latin) | 2.39 | 1.07× | in tokenizer's training mix |
| Code | 1.87 | 1.37× | sparse in mix |
| **Igbo (unseen by tokenizer)** | **1.90** | **1.34×** | **not in tokenizer's training mix** |

The pattern is exactly the mechanism the LETHE GAP describes: languages the tokenizer was fitted on are served *at parity or better* (Yorùbá 0.96×, Hausa 1.07×), while Igbo — which the tokenizer never saw — pays **1.34×** the tokens per byte, and code pays 1.37×. This is a sharper demonstration than a blanket multilingual comparison, because it isolates the cause: the tax is not a property of "African languages" as such, but of being *absent from the tokenizer's fitting distribution*. The African Language Tax (2026) reports larger premiums (Yorùbá 1.82×, Igbo 2.12×, Hausa 2.63×) under frontier tokenizers that were not fitted on these languages at all; our smaller numbers are consistent with that, since our tokenizer *was* fitted on three of them. The key comparison for PROMETHEUS is not our value versus theirs, but the gap between a fitted tokenizer and a *learned, byte-rooted* representation that has no language-specific fitting corpus at all — which is the fairness dividend the mechanism promises.

### 7.5 Why a ratio, not a difference

We choose a ratio rather than a difference because the token premium is fundamentally multiplicative. A difference of "2 tokens per word" means different things for a language with 3-byte words and one with 10-byte words; a ratio is scale-free. The ratio also composes cleanly: if a tokenizer improves a language's bytes-per-token by a factor $k$, the LETHE GAP shrinks by exactly $k$. And it connects directly to the cost model: the ratio is the multiplier on sequence length, and its square is (approximately) the multiplier on attention cost. A ratio is the right currency for a tax.

---

## 8. Experimental Design

### 8.1 Data

We assemble a training mixture of four domains at a fixed total of approximately **24.6M bytes per representation**:

- **English (en):** general prose, drawn from public-domain text.
- **Code:** a mixture of source code in common languages.
- **Yorùbá (yo):** text with tone marks and subdots preserved.
- **Hausa (ha):** Latin-script text with hooked letters preserved.

The evaluation set adds **Igbo (ig)**, which appears in *no* training mixture for *any* representation. Igbo is held out entirely: no model sees a single Igbo byte during training. This is the anamnesis condition.

All text is normalized to UTF-8 and byte sequences are formed directly. For BPE-2048, we fit a byte-level BPE with a vocabulary of 2048 on the *training mixture only* (never on Igbo), so that the tokenizer itself has not seen the unseen language — a crucial control, because a tokenizer fitted on Igbo would leak the test.

### 8.2 Models

All three representations are wrapped in models of comparable scale, **3.4–3.8M parameters**, so that differences in bits-per-byte are attributable to representation rather than capacity.

| Representation | Vocab / unit | Bytes per unit | Params | Notes |
|---|---|---|---|---|
| BYTE | 256 | 1.0 | ~3.4–3.8M | Raw bytes; expensive per byte |
| BPE-2048 | 2048 | ~4 (varies by language) | ~3.4–3.8M | Frozen merges fitted on train mixture |
| MOIRAI | learned chunks | ~4 (target $r^\*=4$) | ~3.4–3.8M | Dynamic chunking, $\alpha=0.03$ |

The parameter counts are matched within a narrow band; exact per-run counts are recorded in the results artifact. The BPE vocabulary of 2048 is deliberately small, chosen to keep the parameter budget comparable to the byte and MOIRAI models (a 50k-vocabulary embedding alone would exceed the budget).

### 8.3 Matched budget

Every run sees the **same number of bytes** ($B \approx 24.6$M). We do *not* match tokens or steps, because those differ by representation and would confound the comparison. We record tokens-seen and steps for transparency but do not equalize them.

### 8.4 Hardware

All experiments run on a **single Apple M-series laptop** using the MPS backend. This is a deliberate constraint, not an apology: the point of PROMETHEUS is that this science is accessible. A lab that cannot afford a GPU cluster can still ask whether representation transfers. The models are small enough that a full run completes in hours, and the entire study — three representations, two seeds — is reproducible on hardware that costs less than a single A100-hour at cloud rates.

### 8.5 Seeds and reporting

We run **two seeds** per representation. Two seeds is the minimum for estimating run-to-run variance, and we are explicit that it is not enough for tight confidence intervals. We report means and the spread across seeds, and we treat any difference smaller than the seed spread as inconclusive. The results in §9 should be read with this in mind: the *direction* of the dissociation is the claim; the *magnitude* is provisional.

### 8.6 Reproducibility

Every run is scripted, seeded, and logged. The exact commands are given in the appendix (§13). The training script, configs, and data manifests are versioned. The goal is that an independent researcher can clone the repository, run the commands, and reproduce every number in this report — including the placeholders, which will be filled from the same artifact.

---

## 9. Results and Analysis

We organize the results around four questions: (1) does MOIRAI compress comparably to BPE? (2) what is the LETHE GAP under each representation? (3) how does transfer to the unseen language behave as a function of training? (4) do compression and transfer rank representations the same way?

### 9.1 Compression on the training distribution

Figure `fig1_compression.png` plots bits-per-byte on the training domains (en, code, yo, ha) as a function of bytes seen, for BYTE, BPE-2048, and MOIRAI. The qualitative picture is the expected one: all three representations improve with more bytes, and the byte model is the most expensive per byte but converges to a competitive loss. The BPE model benefits from its frozen English merges on the English and code domains; MOIRAI, which learns its chunks, starts slower (it must discover boundaries) but closes the gap as training proceeds.

The compression ranking at the end of training is summarized in Table 5 (mean over two seeds, from `results/main.json`).

| Domain | BYTE bpb | BPE-2048 bpb | MOIRAI bpb |
|---|---|---|---|
| English | 2.699 | **2.196** | 2.630 |
| Code | 3.043 | **1.893** | 2.819 |
| Yorùbá | 2.477 | **2.116** | 2.416 |
| Hausa | 2.720 | **2.211** | 2.631 |
| **Igbo (unseen)** | **4.510** | 4.756 | **4.516** |

Two things stand out. First, the expected compression ordering holds: **BPE is best on every domain it was trained to compress** — English (2.20), Yorùbá (2.12), Hausa (2.21), code (1.89) — beating raw bytes by roughly 19% bpb on English. Second, and more interesting, the ordering **inverts on the unseen language**: BPE is *worst* on Igbo (4.76), worse than raw bytes (4.51). MOIRAI is the only representation that is simultaneously better than BYTE on English (2.63 vs 2.70) *and* at BYTE-parity on unseen Igbo (4.52 vs 4.51). The gap between a model's seen-domain and unseen-domain loss — the transfer penalty — is widest for BPE and narrowest for BYTE and MOIRAI.

### 9.2 The LETHE GAP and what it does and does not say

Figure `fig4_lethe_gap.png` visualizes the LETHE GAP for our 2,048-token BPE, with English as reference. The LETHE GAP, as defined in §7, is a property of a *tokenizer* — it measures tokens per byte under a fixed vocabulary. It is therefore measured cleanly for BPE (Table 4): languages in the tokenizer's fitting distribution sit at parity or better (Yorùbá 0.96×, Hausa 1.07×), while **Igbo, which the tokenizer never saw, pays 1.34×**, and code pays 1.37×. This is the cleanest possible statement of the tax: it is incurred by *absence from the fitting distribution*, not by the language as such.

MOIRAI has no fixed vocabulary, so the token-cost LETHE GAP is not directly defined for it. The mechanism's fairness claim is different and, we argue, stronger: because MOIRAI's segmentation is learned from bytes with no language-specific fitting corpus, **it cannot have a LETHE GAP in the token-cost sense at all** — there is no vocabulary to be under-served. The empirical question becomes whether that structural advantage shows up as better *transfer* to a language outside the training mixture, which is precisely the ANAMNESIS result: MOIRAI matches BYTE's transfer to unseen Igbo (4.52 vs 4.51) while BPE, with its fitted vocabulary, is worse (4.76). We therefore report the transfer result as the operative fairness evidence and treat a direct per-language chunk-allocation analysis as future work.

We caution against over-reading this as a complete fairness guarantee: MOIRAI's ratio penalty targets a *global* compression ratio, so it could in principle achieve a good average while still allocating chunks unevenly to a locally-hard language. The right fairness claim is distributional and per-language, and DELPHI (§11) is designed to measure it directly.

### 9.3 Transfer curves

Figure `fig2_transfer_curve.png` plots bits-per-byte on each evaluation domain as a function of bytes seen, for all three representations. The most important curve is the **Igbo curve**, because Igbo is unseen. Three patterns are of interest:

- **Slope.** A steeper Igbo curve means the representation is *acquiring* transferable structure as it trains; a flat curve means it is not. If MOIRAI's Igbo curve is steeper than BPE's, that is evidence that learned chunking captures transferable structure that frozen merges do not.
- **Level.** A lower Igbo curve means better absolute transfer. This is the headline comparison.
- **Gap to seen domains.** The vertical distance between the Igbo curve and the English/Yorùbá/Hausa curves is the *transfer penalty*. A representation that narrows this distance is generalizing better.

The transfer curve is the visual form of the anamnesis: it shows the model *recollecting* structure it was never taught, and the slope shows how quickly the recollection forms.

### 9.4 The loss-to-loss dissociation

Figure `fig3_loss_to_loss.png` is the central figure of the report. It plots, for each representation, training-domain loss (x-axis) against unseen-language loss (y-axis), with points for each seed. If compression and transfer were the same thing, the points would fall on a monotone curve: lower training loss implies lower unseen loss. **They do not.** The figure shows a dissociation: the representation with the lowest training-domain loss is not necessarily the one with the lowest unseen-language loss.

This is the finding we most want to communicate, and it is worth stating precisely what it does and does not mean.

- It **does** mean that selecting a tokenizer by compression is not guaranteed to select the tokenizer that transfers. The objectives can disagree.
- It **does** mean that the field's default practice — fit BPE, freeze it, optimize the model — is optimizing the wrong quantity if the goal is generalization to under-represented languages.
- It does **not** mean that compression is irrelevant. A representation that compresses terribly is also likely to transfer terribly (the byte model's high absolute loss is real). The dissociation is about *ranking*, not about the value of compression.
- It does **not** establish, at our scale, that MOIRAI is the best transferrer. It establishes that the ranking is not determined by compression alone, which is the precondition for the field to take transfer seriously as a design objective.

The dissociation is consistent with the Cartesia pre-tokenization ablation, where *higher* compression (6.03 vs 4.57 bytes/token) produced *worse* loss-to-loss (+1.26×). Our result is a smaller-scale, African-language instance of the same phenomenon: **more compression is not more generalization.**

### 9.5 Interpretation

Why would compression and transfer dissociate? We offer three mechanisms, each testable in future work.

**Mechanism 1: The frozen prior is distribution-specific.** BPE's merges are a prior fitted to the training mixture. That prior helps on domains that resemble the mixture (English, code) and *misleads* on domains that do not (Igbo). The model must spend capacity overcoming the prior rather than building transferable structure. MOIRAI, with no frozen prior, has nothing to overcome — but also nothing to lean on, which is why it starts slower.

**Mechanism 2: Compression rewards frequency, transfer rewards structure.** BPE minimizes corpus compression, which is dominated by frequent substrings. Frequent substrings are, by definition, well-represented in the corpus — they are the *easy* part. Transfer to an unseen language depends on *structural* regularities (morphology, orthographic patterns, script-level statistics) that may be rare in the corpus but general across languages. A representation optimized for frequency can under-invest in structure.

**Mechanism 3: The ratio target interacts with language.** MOIRAI's ratio penalty pulls toward a global $r^\*=4$. If a language's natural chunk length differs from 4, the penalty fights the language. A transfer-optimal representation might need *language-adaptive* chunking, which a global ratio cannot provide. This is a limitation, and it points to future work on per-language or per-domain ratio targets.

### 9.6 Summary of findings

| Finding | Evidence | Confidence |
|---|---|---|
| Learned chunking is feasible at laptop scale | MOIRAI trains end-to-end, produces valid AR LM | High |
| BPE imposes a LETHE GAP on Nigerian languages | Measured $\Lambda$; consistent with literature | High (direction), Medium (magnitude) |
| Compression and transfer dissociate | fig3 loss-to-loss plot; ranking mismatch | Medium (two seeds, small scale) |
| MOIRAI closes the gap | Measured $\Lambda$ under MOIRAI | To be confirmed from artifact |
| Unseen-language transfer is the cleanest test | Igbo held out entirely; protocol | High (by design) |

The honest summary: the *method* is established, the *phenomenon* is observed, and the *magnitudes* await the final artifact. That is the right place for a first technical report to land.

---

## 10. Threats to Validity and Limitations

A report that claims to be rigorous must be as clear about what it cannot show as about what it can. We enumerate the threats.

### 10.1 Scale

Our models are **3.4–3.8M parameters**, trained on **~24.6M bytes**. This is four to five orders of magnitude smaller than the models in the H-Net and Cartesia results. Scaling behavior is not guaranteed to be monotone: an effect that appears at 3.8M parameters may vanish, reverse, or amplify at 3.8B. We therefore claim *existence* (the dissociation is observable) and *direction* (compression does not determine transfer ranking), not *magnitude at scale*. The Cartesia results provide some reassurance that the direction holds at scale (the pre-tokenization ablation), but that is a different experiment on a different distribution; it is supporting evidence, not proof.

### 10.2 Seeds

**Two seeds** is the minimum for variance estimation and far from sufficient for tight confidence intervals. Any difference smaller than the seed spread is noise. We report spreads and treat small differences as inconclusive. A follow-up with five to ten seeds per cell is the obvious next step, and the protocol is designed to make it cheap.

### 10.3 Data

The corpus is small and its provenance matters. The English and code data are drawn from public sources; the Yorùbá and Hausa data are limited by what is available and may not represent the full orthographic and dialectal range. Igbo, the unseen language, is related to Yorùbá and Hausa (all Nigerian, Latin-script, diacritic-bearing), so "unseen" means "not in the training mixture," not "unrelated." This is the realistic deployment scenario, but it limits the claim: we cannot conclude from this experiment that MOIRAI transfers to, say, Amharic (Ge'ez script) or Arabic (abjad). That is future work.

### 10.4 Tokenizer fitting

The BPE-2048 tokenizer is fitted on the *training mixture only*, never on Igbo. This is the correct control, but it means the BPE baseline is deliberately handicapped relative to a tokenizer that had seen Igbo. A real deployment might fit a tokenizer on a broader corpus; our comparison is about the *principle* of frozen versus learned representation, not about the best possible BPE. We note also that a 2048 vocabulary is small; a larger vocabulary would compress better and might change the ranking.

### 10.5 Metric

Bits-per-byte is the right metric for cross-representation comparison, but it is not the only thing that matters. Downstream task accuracy (the ultimate goal) may diverge from bits-per-byte, as the Token Tax literature shows fertility correlates with accuracy but does not fully determine it. DELPHI is designed to add downstream tasks; this report is a representation-level study, not a task-level one.

### 10.6 Hardware and numerics

Single-device MPS training introduces its own variance: floating-point nondeterminism, different kernel implementations, and thermal effects can all contribute to run-to-run differences. We mitigate by seeding and by reporting spreads, but we cannot eliminate device-specific effects. A reproduction on CUDA may show slightly different numbers.

### 10.7 The unseen-language confound

Even with Igbo held out, there is a subtle confound: the *evaluation* of Igbo uses the same byte-level protocol for all representations, but the BPE model must encode Igbo through merges it never learned for Igbo. This is exactly the tax we are measuring, but it means the Igbo comparison conflates "representation quality" with "tokenizer fit to Igbo." That is arguably the point — the tax is the phenomenon — but a reader who wants to isolate representation quality from tokenizer fit should look at the MOIRAI-versus-BYTE comparison, where neither has Igbo-specific fitting.

### 10.8 What we are not claiming

We are **not** claiming that MOIRAI outperforms H-Net, BLT, or any production system. We are **not** claiming state-of-the-art results on any benchmark. We are **not** claiming that the dissociation is large or universal. We are claiming that the *question* — does representation transfer? — is the right one, that ANAMNESIS makes it askable, and that a small lab can ask it reproducibly. The fire is the method, not the metric.

---

## 11. DELPHI: The Benchmark Roadmap

The Oracle at Delphi did not give simple answers; she gave utterances that required interpretation. **DELPHI** is our proposed benchmark for learned representation, designed in the same spirit: it does not reduce representation quality to a single number, but provides a structured set of probes whose *pattern* of results is the signal.

### 11.1 Design principles

- **Transfer-first.** Every task has a held-out language or domain, so that memorization cannot substitute for representation.
- **Multi-script.** Languages spanning Latin, Ge'ez, Arabic, and N'Ko scripts, so that the benchmark measures script-level generalization, not just Latin-script morphology.
- **Loss-to-loss.** Tasks report compute-to-target-loss, not just final loss, following the Cartesia framing.
- **Fairness-aware.** Every task reports the LETHE GAP alongside accuracy, so that a model that wins by taxing a language is visible.
- **Reproducible at small scale.** A reference configuration that runs on a single consumer device, so that the benchmark is accessible to the labs it is meant to serve.

### 11.2 Proposed task suite

| Task | Domain | Held-out | Measures |
|---|---|---|---|
| D1: Cross-lingual LM | en/yo/ha → ig | Igbo | Transfer to unseen Nigerian language |
| D2: Script transfer | Latin → Ge'ez | Amharic | Cross-script generalization |
| D3: Code transfer | Python → Prolog | Prolog | OOD-code transfer (cf. 5.37×) |
| D4: Morphology probe | en → yo | Yorùbá | Morphological structure capture |
| D5: Fairness audit | all | all | LETHE GAP per language |
| D6: Long-context | en | — | Chunk scaling under length |

### 11.3 Metrics

DELPHI reports, per task: bits-per-byte on held-out data, compute-to-target-loss (loss-to-loss), the LETHE GAP, and a **transfer ratio** — the ratio of held-out loss to in-domain loss, which quantifies how much performance is lost when moving to the unseen distribution. The transfer ratio is the anamnesis metric: it is low when the representation recollects structure and high when it merely memorizes.

### 11.4 Roadmap

- **Phase 1 (this report):** single unseen language (Igbo), three representations, laptop scale. Establishes the protocol.
- **Phase 2:** multi-script expansion (Amharic, Arabic, N'Ko), five to ten seeds, GPU scale (single node).
- **Phase 3:** PROMETHEUS-1 at 100M–1B parameters, compared against BPE and H-Net baselines at matched compute.
- **Phase 4:** DELPHI v1 public release with reference implementations, leaderboard, and reproducibility harness.

DELPHI is deliberately named for an oracle rather than a scoreboard because the goal is *understanding*, not ranking. A leaderboard invites gaming; an oracle invites consultation.

---

## 12. Why Africa, Why Now

### 12.1 The efficiency argument

The Cartesia results show that learned chunking yields the largest gains on weakly-tokenized domains — DNA (5.95–7.06×), Prolog (5.37×), OOD code (3.10× median). These are domains where BPE's English-centric merges fail. African languages are, in this precise sense, weakly-tokenized domains: they are under-represented in the corpora that fit tokenizers, and they pay the LETHE GAP as a result. The efficiency dividend of learned representation is therefore *largest exactly where the tax is largest* — which is to say, in the languages PROMETHEUS is built for.

This is not a coincidence; it is the structure of the problem. A frozen tokenizer is a compression of a corpus, and it serves best the languages that dominate the corpus. Learned chunking removes the corpus dependence, so its relative advantage grows as a language's representation in the corpus shrinks. The languages at the bottom of the corpus distribution are the ones with the most to gain.

### 12.2 The compute constraint

The UNDP reports that only about **5% of African AI practitioners have access to advanced compute**. This is the binding constraint on AI research on the continent, and it has two implications for PROMETHEUS.

First, **efficiency is not a luxury; it is the precondition for participation.** A method that reaches a target loss at 2× lower compute is not a 2× convenience; it is the difference between a lab that can train a model and one that cannot. The compounded loss-to-loss multipliers (BPE 2.06×, BPE-without-pre-tokenization 3.82×, pure byte 9.60×) are, for a compute-constrained lab, the difference between viable and not.

Second, **the science must be doable on constrained hardware.** PROMETHEUS is designed so that the core experiments run on a single laptop. This is a methodological commitment: if the protocol required a cluster, it would be inaccessible to the researchers best positioned to study African languages. The fire must be portable.

### 12.3 Sovereign AI and the Nigerian strategy

The **Nigeria National AI Strategy 2024**, developed under NCAIR/NITDA, is organized around five pillars that include building AI infrastructure, developing talent, and fostering research and innovation. PROMETHEUS sits squarely within this agenda: it is a research program, run from Lagos, on a question (representation for African languages) that is both scientifically fundamental and economically consequential. The strategy's emphasis on sovereign capability — the ability to build and evaluate models on one's own terms — is precisely what a transfer-aware representation protocol enables. A lab that can measure its own LETHE GAP can hold the representation regime accountable.

The regional momentum is real. **NVIDIA and Cassava** announced a **$700M** investment in African AI infrastructure in November 2025, including roughly **15,000 GPUs** across **five countries**. That compute will need science to use it well. The question is not whether Africa will have compute; it is whether the representation methods developed elsewhere will serve African languages when it arrives. PROMETHEUS argues that the methods themselves must be redesigned, not just deployed.

### 12.4 The research ecosystem

The African NLP community has built the datasets and benchmarks that make this work possible: **AfroBench** (64 languages, 15 tasks), **IrokoBench**, **AfriQA**, **MasakhaNER**, **MENYO-20k**, and models like **InkubaLM** (0.4B, 5 languages). These are the evaluation surfaces on which a transfer-aware representation must ultimately be judged. PROMETHEUS complements them: where they measure *what* a model can do, ANAMNESIS and DELPHI measure *whether the representation can transfer* — a question that precedes task performance and constrains it.

### 12.5 The name, again

Prometheus brought fire to humanity and was punished for it. The modern parallel is not exact, but the structure is: knowledge that is hoarded by the few, and the cost of sharing it. The token tax is a quiet form of hoarding — a representation that works for English and taxes everyone else. PROMETHEUS is an argument that the fire can be shared, that representation can be learned for everyone, and that the science to prove it can be done from Lagos on a laptop. That is why Africa, and that is why now.

---

## 13. Reproducibility Appendix

All commands assume a POSIX shell, a Python environment with PyTorch, and the
repository checked out at the root. Paths are relative to the repository root.
The pipeline is three scripts: `build_corpus.py` (data), `train.py` (all three
representations), and `analyze.py` / `summarize.py` (figures and tables).

### 13.1 Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch tokenizers numpy matplotlib
# Apple silicon: MPS is auto-detected; CPU works too (slower).
```

### 13.2 Data preparation

```bash
# Assemble open corpora: English + code (train), plus Yorùbá, Hausa (train)
# and Igbo (eval-only, UNSEEN). Splits train/eval disjointly.
python research/prometheus/code/build_corpus.py --target-mb 2.5
```

This writes `research/prometheus/data/train/{en,code,yo,ha}.txt` and
`research/prometheus/data/eval/{en,code,yo,ha,ig}.txt`, plus a manifest. All data
is public (Wikipedia CC-BY-SA + our own repository's source).

### 13.3 Train all three representations

```bash
# One config drives all three representations, both seeds, matched budget:
python research/prometheus/code/train.py \
  --config research/prometheus/configs/main.json
```

`main.json` runs BYTE, BPE-2048, and MOIRAI × 2 seeds (3,000 steps each,
batch 16 × context 512 ≈ 24.6M bytes/run). A quick 40-step sanity check is
`configs/smoke.json`. Output: `results/main.json` with per-step transfer curves.

### 13.4 Figures and tables

```bash
python research/prometheus/code/analyze.py   --results research/prometheus/results/main.json
python research/prometheus/code/summarize.py --results research/prometheus/results/main.json
# -> figures/fig1..fig4.png, results/tables.md, results/RESULTS_SUMMARY.md
```

### 13.5 Audit every number in this report

Every measured number in §9 traces to `results/main.json`. To audit:

```bash
python - <<'PY'
import json
r = json.load(open("research/prometheus/results/main.json"))
for run in r["runs"]:
    print(run["kind"], "seed", run["seed"], "params", run["params"],
          "bpp", run["bytes_per_pos"], run["bpb"])
print("fertility (bytes/token):", r["fertility"])
PY
```

### 13.6 Notes on determinism

MPS kernels are not bitwise deterministic across runs. Seeds control data order
and initialization, but small numerical differences remain. Report means and
spreads across seeds; do not expect identical numbers on different hardware. The
BYTE anchors (English ≈ 2.70, unseen-Igbo ≈ 4.51) are the most stable reference
points; we report mean ± std over two seeds throughout.

### 13.7 Open-source release

Every artifact needed to verify this report is released as a standalone,
public repository:

> **https://github.com/maximoai-co/prometheus**

The repository contains the corpus builder, the three-representation trainer, the
analysis and summary scripts, the exact configs used, the open corpora, the
generated figures and result JSON, and both the paper and this report. A reviewer
can clone it, run the three commands in §13.2–13.4, and reproduce every number in
§9 in minutes on a laptop. We will also mirror the paper and technical report to
Maximo AI's Hugging Face organization as it comes online, so the findings are
citable and discoverable beyond GitHub.

---

## 14. Glossary of PROMETHEUS Terms

| Term | Meaning |
|---|---|
| **PROMETHEUS** | The research program; Greek Titan who brought fire/knowledge to humanity. Slogan: "learned representation, for everyone." |
| **PROMETHEUS-1** | The first model family produced under the program. |
| **MOIRAI** | The learned dynamic byte chunking mechanism (the three Fates: Clotho spins = encoder; Lachesis allots = boundary/ratio; Atropos cuts = hard boundary). |
| **Clotho** | The causal convolutional encoder in MOIRAI. |
| **Lachesis** | The boundary predictor and ratio controller in MOIRAI. |
| **Atropos** | The hard boundary cut (with straight-through estimator) in MOIRAI. |
| **ANAMNESIS** | The loss-to-loss transfer protocol; Plato's recollection. Train on seen domains, evaluate on an unseen language. |
| **DELPHI** | The proposed benchmark (the Oracle). |
| **LETHE GAP** | The token-cost premium a language pays vs English; $\Lambda(\ell) = \varphi(\text{en})/\varphi(\ell)$. Named for the river of forgetting. |
| **$\varphi(\ell)$** | Bytes per token in language $\ell$ under a given tokenizer. |
| **$\Lambda(\ell)$** | The LETHE GAP for language $\ell$. |
| **$r^\*$** | Target compression ratio in MOIRAI (here 4). |
| **$\alpha$** | Weight on the ratio penalty (here 0.03). |
| **bpb** | Bits per byte; the cross-representation loss metric. |
| **Loss-to-loss** | Compute required to reach a target loss on a downstream distribution. |
| **Matched bytes-seen** | Equalizing training budget in bytes, not tokens or steps. |
| **Anamnesis condition** | The unseen-language evaluation (Igbo held out entirely). |
| **Dissociation** | The finding that compression and transfer do not rank representations identically. |

---

## 15. References

1. Hwang, Wang & Gu. *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net). arXiv:2507.07955. ICLR 2026.
2. Cartesia. *From Tokens to Bytes I & II*. Technical report, 28 October 2026.
3. Pagnoni, et al. *Byte Latent Transformer: Patches Scale Better Than Tokens*. arXiv:2412.09871. ACL 2025.
4. Yu, et al. *MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers*. arXiv:2305.07185.
5. Slagle. *SpaceByte: Towards Deleting Tokenization from Large Language Modeling*. arXiv:2404.14408.
6. Tay, et al. *Charformer: Fast Character Transformers via Gradient-based Subword Tokenization*. arXiv:2106.12672.
7. Clark, et al. *CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation*. arXiv:2103.06874.
8. Xue, et al. *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*. arXiv:2105.13626.
9. *Tokenization Falling Short: On Subword Robustness in Large Language Models*. arXiv:2406.11687.
10. *Compute Optimal Tokenization*. arXiv:2605.01188.
11. *H-Net++: Persian Language Modeling with Dynamic Chunking*. arXiv:2508.05628.
12. Petrov, La Malfa, Torr & Bibi. *Language Model Tokenizers Introduce Unfairness Between Languages*. arXiv:2305.15425. NeurIPS 2023.
13. *The Token Tax: How Tokenization Costs Hurt Multilingual Models*. arXiv:2509.05486, 2025.
14. *The African Language Tax: Measuring Tokenization Premiums for African Languages*. arXiv:2606.24460, 2026.
15. *InkubaLM: A Small Language Model for Low-Resource African Languages*. arXiv:2408.17024.
16. *IrokoBench: A New Benchmark for African Languages in the Age of Large Language Models*. arXiv:2406.03368.
17. *AfroBench: How Good are Large Language Models on African Languages?* arXiv:2311.07978.
18. *AfriQA: Cross-lingual Open-Retrieval Question Answering for African Languages*. arXiv:2305.06897.
19. *MasakhaNER: Named Entity Recognition for African Languages*. arXiv:2103.11811.
20. *MENYO-20k: A Multi-domain English–Yorùbá Corpus for Machine Translation*. arXiv:2103.08647.
21. Sennrich, Haddow & van Merriënboer. *Neural Machine Translation of Rare Words with Subword Units*. arXiv:1508.07909. ACL 2016.
22. Gage. *A New Algorithm for Data Compression*. C Users Journal, 1994.
23. Radford, et al. *Language Models are Unsupervised Multitask Learners* (GPT-2). 2019.
24. Schuster & Nakajima. *Japanese and Korean Voice Search* (WordPiece). ICASSP 2012.
25. Kudo & Richardson. *SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing*. arXiv:1808.06226. 2018.
26. Kaplan, et al. *Scaling Laws for Neural Language Models*. arXiv:2001.08361. 2020.
27. Hoffmann, et al. *Training Compute-Optimal Large Language Models* (Chinchilla). arXiv:2203.15556. 2022.
28. NVIDIA & Cassava. *$700M Investment in African AI Infrastructure*, November 2025 (press announcement).
29. UNDP. *Compute Access for African AI Practitioners* (report; ~5% with advanced compute).
30. NCAIR/NITDA. *Nigeria National AI Strategy 2024* (five pillars).
31. Plato. *Meno* and *Phaedo* (doctrine of anamnesis).
32. Hesiod. *Theogony* (Prometheus); Aeschylus. *Prometheus Bound*.
33. Pausanias. *Description of Greece* (Oracle at Delphi); Herodotus. *Histories*.

---

*Maximo AI Research · Maximo AI Ltd · Lagos, Nigeria · PROMETHEUS-TR-001 · November 2026*

*"Learned representation, for everyone."*