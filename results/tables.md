# PROMETHEUS result tables

## Model size (params)

| representation | params | bytes/pos |
|---|---|---|
| BYTE (raw) | 3.36M | 1.00 |
| BPE (subword) | 4.28M | 2.27 |
| MOIRAI (PROMETHEUS) | 5.43M | 5.18 |

## Final bits/byte per eval domain (mean over seeds)

| representation | code | en | ha | ig | yo |
|---|---|---|---|---|---|
| BYTE (raw) | 3.043 | 2.699 | 2.720 | 4.510 | 2.477 |
| BPE (subword) | 1.893 | 2.196 | 2.211 | 4.756 | 2.116 |
| MOIRAI (PROMETHEUS) | 2.819 | 2.630 | 2.631 | 4.516 | 2.416 |

## LETHE GAP (bytes/token, BPE)

| lang | bytes/token | tokens/byte vs English |
|---|---|---|
| code | 1.87 | 1.37x |
| en | 2.55 | 1.00x |
| ha | 2.39 | 1.07x |
| yo | 2.65 | 0.96x |
| ig | 1.90 | 1.34x |