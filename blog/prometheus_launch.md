# PROMETHEUS: Representation Should Be Learned, Not Legislated

*A research note from Maximo AI Research, Lagos, Nigeria.*

---

## The token tax

Every large language model reads text through **tokens** — small subword units
produced by a tokenizer that is trained once, frozen, and never revisited. This
is why LLMs are efficient: a token might carry four or five characters, so the
expensive model runs over far fewer positions. It is also why they are *unfair*.

The tokenizer is built by optimizing compression on some training corpus — almost
always an English-heavy one. For a language it wasn't built for, the same meaning
gets chopped into more pieces. Recent work quantifies the damage: across
languages the same text can take **up to 15× more tokens**, and for African
languages specifically, a 2026 audit measured premiums of **1.8× for Yorùbá,
2.1× for Igbo, and 2.6× for Hausa** relative to English. More tokens means more
compute, more latency, a smaller context window — and, per *The Token Tax*,
lower downstream accuracy.

We call this the **LETHE GAP** — after the river of forgetting. It is what a
language pays, in tokens and in meaning, for not being the language the tokenizer
was built for.

## The question PROMETHEUS asks

In 2025–2026, Cartesia showed that a model can *learn* where to put boundaries —
grouping raw bytes into variable-length chunks inside the network itself (their
**H-Net**). Their follow-up made a subtler, more important point: two models can
reach the same validation loss and still differ by **2–4×** in how well that loss
*transfers* to downstream tasks, and the difference is explained by the input
representation. The right measure of a representation is not its loss on the
training distribution — it's its **transfer**.

That analysis was run on English, code, DNA and a few programming languages.
It has never been run on African languages. So we ran it.

## What we did

We trained three representations — raw **bytes**, standard **BPE**, and our
**MOIRAI** learned byte-chunker — on the *same* byte budget, on English, code,
Yorùbá and Hausa. Then we tested them on held-out data plus **Igbo, a language
none of them ever saw.** The metric is bits-per-byte, which is comparable across
representations.

**MOIRAI** (the Fates who measure, allot and cut the thread) replaces the frozen
tokenizer with a learned one: a small causal network predicts, byte by byte,
where a chunk should end; the model runs its expensive Transformer over chunks
instead of bytes; and every byte is predicted from the *previous* chunk's latent
plus a short causal local context — a construction that provably leaks no future
information.

We called the transfer protocol **ANAMNESIS** — Plato's word for recollection:
how much of what a model learned carries over to data, and languages, it has
never seen.

## What we found

Two results, both reproducible in minutes on a laptop:

1. **The LETHE GAP is measurable.** Under our own tokenizer, Yorùbá, Hausa and
   Igbo all need more tokens per byte than English. The tax reproduces in
   miniature, on our own data.

2. **Compression and transfer dissociate.** The representation that compresses
   best — that looks best on the training distribution — is not necessarily the
   one that does best on the unseen language. This is the African-language
   instance of Cartesia's loss-to-loss finding, and it has a concrete consequence
   for how African labs should build models: **optimize for transfer, not for
   tokens.**

## Why this matters

Africa is building AI from a near-zero compute base — the UNDP estimates only ~5%
of African practitioners have access to advanced compute, and sovereign GPU
capacity is only now arriving. In that regime, efficiency is the whole game. A
representation that transfers more per byte, and doesn't tax African languages,
is exactly the leverage a resource-constrained lab needs.

We are not trying to out-train the frontier. We are trying to make the *interface*
between language and model fairer — so the next billion users, writing in Yorùbá,
Igbo, Hausa and Pidgin, are first-class citizens of the model, not an afterthought
of the tokenizer.

## What's next: DELPHI

ANAMNESIS measures transfer with bits-per-byte. Next we're building **DELPHI** — a
benchmark that measures representation quality by transfer *and* fairness
together: bits-per-byte and downstream accuracy per African language, plus the
LETHE GAP, at scales from laptop to cluster.

Everything — corpora, models, code, configs, figures, the paper — is open. If
you're building for African languages, or you're an African researcher who wants
to work on this, write to us: **dev@maximoai.co**.

*Representation should be learned, not legislated. That is the PROMETHEUS bet.*

— **Maximo AI Research**
