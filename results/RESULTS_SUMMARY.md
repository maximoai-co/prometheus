# PROMETHEUS — measured results

_Device: mps · config: main · 6 runs (2 seeds × 3 representations)_

## Model size and compression

| Representation | Params | Bytes/position |
|---|---|---|
| BYTE | 3.36M | 1.00 |
| BPE | 4.28M | 2.27 |
| MOIRAI | 5.43M | 5.18 |

## Final bits/byte per eval domain (mean ± std over seeds)

| Representation | en | yo | ha | code | ig (UNSEEN) |
|---|---|---|---|---|---|
| BYTE | 2.699 ± 0.010 | 2.477 ± 0.012 | 2.720 ± 0.001 | 3.043 ± 0.006 | 4.510 ± 0.070 |
| BPE | 2.196 ± 0.008 | 2.116 ± 0.002 | 2.211 ± 0.003 | 1.893 ± 0.007 | 4.756 ± 0.049 |
| MOIRAI | 2.630 ± 0.011 | 2.416 ± 0.000 | 2.631 ± 0.000 | 2.819 ± 0.066 | 4.516 ± 0.028 |

## ANAMNESIS — loss-to-loss dissociation

- Lowest **English** bpb (best on training distribution): **BPE** (2.196)
- Lowest **Igbo** bpb (best on UNSEEN language): **BYTE** (4.510)
- **They differ** → compression and transfer dissociate: BPE wins on English but BYTE transfers best to Igbo.
- BPE vs BYTE: **+18.6%** bpb on English (lower is better) but **+5.4%** on unseen Igbo.

## The LETHE GAP — token cost per language (BPE)

| Language | Bytes/token | Λ = tokens/byte vs English |
|---|---|---|
| en | 2.55 | 1.00× |
| yo | 2.65 | 0.96× |
| ha | 2.39 | 1.07× |
| code | 1.87 | 1.37× |
| ig (unseen in training) | 1.90 | 1.34× |
