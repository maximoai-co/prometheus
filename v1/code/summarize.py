"""Inject measured results into the paper + technical report.

Reads results/main.json, computes the summary numbers (mean over seeds), and
writes a `results/RESULTS_SUMMARY.md` plus a `paper/results_block.md` that the
paper and report reference. This keeps every published number traceable to the
JSON — no hand-copied figures.

Run: python research/prometheus/code/summarize.py --results results/main.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOMS = ["en", "yo", "ha", "code", "ig"]
KINDS = ["byte", "bpe", "moirai"]
LABEL = {"byte": "BYTE", "bpe": "BPE", "moirai": "MOIRAI"}


def mean_std(runs, kind, fn):
    vals = [fn(r) for r in runs if r["kind"] == kind]
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    res = json.loads(Path(args.results).read_text())
    runs = res["runs"]
    fert = res["fertility"]
    en_fert = fert["en"]

    L = []
    L.append("# PROMETHEUS — measured results\n")
    L.append(f"_Device: {res['device']} · config: {res['config']['name']} · "
             f"{len(runs)} runs ({len(set(r['seed'] for r in runs))} seeds × {len(KINDS)} representations)_\n")

    # params + compression
    L.append("## Model size and compression\n")
    L.append("| Representation | Params | Bytes/position |")
    L.append("|---|---|---|")
    for k in KINDS:
        p = mean_std(runs, k, lambda r: r["params"])[0]
        b = mean_std(runs, k, lambda r: r["bytes_per_pos"])[0]
        L.append(f"| {LABEL[k]} | {p/1e6:.2f}M | {b:.2f} |")

    # final bpb
    L.append("\n## Final bits/byte per eval domain (mean ± std over seeds)\n")
    L.append("| Representation | " + " | ".join(
        f"{d}" + (" (UNSEEN)" if d == "ig" else "") for d in DOMS) + " |")
    L.append("|---|" + "|".join(["---"] * len(DOMS)) + "|")
    for k in KINDS:
        row = []
        for d in DOMS:
            m, s = mean_std(runs, k, lambda r, d=d: r["bpb"][d])
            row.append(f"{m:.3f} ± {s:.3f}")
        L.append(f"| {LABEL[k]} | " + " | ".join(row) + " |")

    # ANAMNESIS dissociation: best on train-domain (en) vs best on unseen (ig)
    en_mean = {k: mean_std(runs, k, lambda r: r["bpb"]["en"])[0] for k in KINDS}
    ig_mean = {k: mean_std(runs, k, lambda r: r["bpb"]["ig"])[0] for k in KINDS}
    best_en = min(en_mean, key=en_mean.get)
    best_ig = min(ig_mean, key=ig_mean.get)
    L.append("\n## ANAMNESIS — loss-to-loss dissociation\n")
    L.append(f"- Lowest **English** bpb (best on training distribution): **{LABEL[best_en]}** "
             f"({en_mean[best_en]:.3f})")
    L.append(f"- Lowest **Igbo** bpb (best on UNSEEN language): **{LABEL[best_ig]}** "
             f"({ig_mean[best_ig]:.3f})")
    if best_en != best_ig:
        L.append(f"- **They differ** → compression and transfer dissociate: "
                 f"{LABEL[best_en]} wins on English but {LABEL[best_ig]} transfers best to Igbo.")
    else:
        L.append(f"- Same representation wins both (no dissociation observed at this scale).")
    # quantify: BPE en advantage vs ig penalty relative to byte
    if "byte" in en_mean and "bpe" in en_mean:
        en_gain = (en_mean["byte"] - en_mean["bpe"]) / en_mean["byte"] * 100
        ig_pen = (ig_mean["bpe"] - ig_mean["byte"]) / ig_mean["byte"] * 100
        L.append(f"- BPE vs BYTE: **{en_gain:+.1f}%** bpb on English (lower is better) but "
                 f"**{ig_pen:+.1f}%** on unseen Igbo.")

    # LETHE GAP
    L.append("\n## The LETHE GAP — token cost per language (BPE)\n")
    L.append("| Language | Bytes/token | Λ = tokens/byte vs English |")
    L.append("|---|---|---|")
    for d in DOMS:
        if d in fert:
            lam = en_fert / fert[d]
            tag = " (unseen in training)" if d == "ig" else ""
            L.append(f"| {d}{tag} | {fert[d]:.2f} | {lam:.2f}× |")

    out = "\n".join(L) + "\n"
    (ROOT / "results" / "RESULTS_SUMMARY.md").write_text(out)
    print(out)
    print("wrote results/RESULTS_SUMMARY.md")


if __name__ == "__main__":
    main()
