# arXiv metadata for PROMETHEUS v2 (copy and paste)

arXiv metadata fields accept ASCII only, so accented letters are written as TeX
accents (`Yor\`ub\'a`). The abstract below is 1,833 characters (limit 1,920).

## Title

```
PROMETHEUS: What African Languages Pay for Tokenization, and What Learning to Cut Bytes Changes
```

## Authors

```
Daniel Jonah Johnson
```

Affiliation (entered in the author's arXiv profile, and shown in the PDF):
Maximo AI Research, Maximo AI Ltd, Lagos, Nigeria

## Abstract

```
Before a language model reads a sentence, its tokenizer decides how many positions the sentence costs, and so how much compute, context and money. We measure that cost for African languages and test whether learning where to cut text changes it. DELPHI-0 audits 17 tokenizers on the same 1,012 FLORES-200 sentences in all 56 African languages in FLORES-200 and in English. Under the GPT-4o tokenizer the median African language costs 1.82 times the tokens of English; 18 languages cost more than twice as much, and the two Tifinagh-script languages more than ten times. Writing Yor\`ub\'a with its tone marks costs 1.22 to 1.45 times the tokens of the same text without them, and decomposed Unicode (NFD) costs up to 2.10 times composed text, which matters because 27.6% of the FLORES-200 Yor\`ub\'a test sentences are not in NFC. XLM-R and NLLB-200 silently delete about 17% of Yor\`ub\'a tone marks on decomposed input. We then train byte-level, subword (BPE-8k) and learned-chunking models on English, Yor\`ub\'a, Hausa and Igbo at three sizes and three seeds, on identical bytes. MOIRAI, our open one-stage reimplementation of H-Net dynamic chunking, learns with no vocabulary to compress English to 3.81 bytes per position and keeps that compression on languages it never saw: a Swahili sentence costs it 1.09 times the compute of its English translation, against 1.59 times for BPE. It pays with a loss 0.019 to 0.033 bits per byte above the byte frontier at equal compute, a gap that narrows with scale. A parameter-free rule that forbids chunks from starting inside a character leaves loss on the training languages unchanged and brings every test language, Amharic included, to between 0.87 and 1.18 times the main-network positions of English. Code, data, per-run records and a claim-by-claim verification guide are public.
```

## Comments

```
19 pages, 11 figures, 14 tables. Code, data, per-run records and verification guide: https://github.com/maximoai-co/prometheus
```

## Classification

- Primary: **cs.CL** (Computation and Language)
- Cross-list: **cs.LG** (Machine Learning)

## Licence

**CC BY 4.0.** Anyone may share and adapt the paper with credit. The choice is
irrevocable on arXiv. CC0 would give up the credit requirement as well.

## Other fields

- Journal reference, DOI, report number: leave empty.
- MSC / ACM classes: leave empty.

## Files

Upload `paper/prometheus_v2_arxiv.tar.gz`, which holds `main.tex` and `figures/*.pdf`
and nothing else. arXiv detects pdfLaTeX automatically. There is no BibTeX
step: the references are written into `main.tex`.
