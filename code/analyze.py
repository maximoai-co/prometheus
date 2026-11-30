"""PROMETHEUS analysis: turn results JSON into the paper's figures + tables.

Produces (in research/prometheus/figures/):
  fig1_compression.png    bytes-per-position by representation
  fig2_transfer_curve.png ANAMNESIS: bpb on each eval domain vs training bytes
  fig3_loss_to_loss.png   loss-to-loss: train-domain bpb vs unseen-language bpb
  fig4_lethe_gap.png      LETHE GAP: tokenizer fertility per language
  tables.md               markdown summary tables for the paper

Run: python research/prometheus/code/analyze.py --results results/main.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

COLORS = {"byte": "#d1495b", "bpe": "#2e86ab", "moirai": "#2a9d8f"}
LABELS = {"byte": "BYTE (raw)", "bpe": "BPE (subword)", "moirai": "MOIRAI (PROMETHEUS)"}


def load(path):
    return json.loads(Path(path).read_text())


def agg(runs, kind, key):
    """Mean over seeds for a per-run metric dict."""
    vals = [r[key] for r in runs if r["kind"] == kind]
    return float(np.mean(vals)), float(np.std(vals))


def fig_compression(res, out):
    runs = res["runs"]
    kinds = ["byte", "bpe", "moirai"]
    means = [agg(runs, k, "bytes_per_pos")[0] for k in kinds]
    errs = [agg(runs, k, "bytes_per_pos")[1] for k in kinds]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(3), means, yerr=errs, color=[COLORS[k] for k in kinds], capsize=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels([LABELS[k] for k in kinds], fontsize=9)
    ax.set_ylabel("bytes per model position")
    ax.set_title("Compression: bytes seen per main-network position")
    for i, m in enumerate(means):
        ax.text(i, m + 0.15, f"{m:.2f}x", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_transfer_curve(res, out):
    runs = res["runs"]
    kinds = ["byte", "bpe", "moirai"]
    domains = ["en", "yo", "ig"]
    fig, axes = plt.subplots(1, len(domains), figsize=(13, 4), sharey=True)
    for ax, dom in zip(axes, domains):
        for k in kinds:
            curves = [r["curve"] for r in runs if r["kind"] == k]
            if not curves:
                continue
            # align by step
            steps = curves[0]["step"] if False else [p["step"] for p in curves[0]]
            arr = np.array([[p["bpb"][dom] for p in c] for c in curves])
            m = arr.mean(0)
            ax.plot([p["bytes_seen"] / 1e6 for p in curves[0]], m, marker="o",
                    label=LABELS[k], color=COLORS[k])
        ax.set_title(f"eval: {dom}" + (" (UNSEEN)" if dom == "ig" else ""))
        ax.set_xlabel("training bytes (M)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("bits per byte")
    axes[0].legend(fontsize=8)
    fig.suptitle("ANAMNESIS: transfer of learned representation to new distributions")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_loss_to_loss(res, out):
    """At the final checkpoint, plot train-domain (en) bpb vs unseen (ig) bpb."""
    runs = res["runs"]
    kinds = ["byte", "bpe", "moirai"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in kinds:
        rs = [r for r in runs if r["kind"] == k]
        xs = [r["bpb"]["en"] for r in rs]
        ys = [r["bpb"]["ig"] for r in rs]
        ax.scatter(xs, ys, s=70, color=COLORS[k], label=LABELS[k], zorder=3)
    ax.set_xlabel("bits/byte on English (train domain)")
    ax.set_ylabel("bits/byte on Igbo (UNSEEN language)")
    ax.set_title("ANAMNESIS loss-to-loss: at matched budget, which\nrepresentation transfers to an unseen language?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_lethe_gap(res, out):
    fert = res["fertility"]
    langs = [l for l in ["en", "yo", "ha", "ig", "code"] if l in fert]
    en = fert.get("en", 1.0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [fert[l] for l in langs]
    gap = [en / fert[l] for l in langs]  # token-cost premium vs English
    bars = ax.bar(langs, gap, color=["#2a9d8f" if l == "en" else "#e76f51" for l in langs])
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_ylabel("LETHE GAP: relative tokens per byte vs English")
    ax.set_title("The LETHE GAP: what non-English text pays in tokens\n(>1 = more tokens = more compute per byte)")
    for b, g in zip(bars, gap):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.01, f"{g:.2f}x", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def tables(res):
    runs = res["runs"]
    kinds = ["byte", "bpe", "moirai"]
    doms = sorted({d for r in runs for d in r["bpb"]})
    lines = ["# PROMETHEUS result tables\n"]
    # params
    lines.append("## Model size (params)\n")
    lines.append("| representation | params | bytes/pos |")
    lines.append("|---|---|---|")
    for k in kinds:
        p = agg(runs, k, "params")[0]
        b = agg(runs, k, "bytes_per_pos")[0]
        lines.append(f"| {LABELS[k]} | {p/1e6:.2f}M | {b:.2f} |")
    # bpb final
    lines.append("\n## Final bits/byte per eval domain (mean over seeds)\n")
    lines.append("| representation | " + " | ".join(doms) + " |")
    lines.append("|---|" + "|".join(["---"] * len(doms)) + "|")
    for k in kinds:
        row = []
        for d in doms:
            vals = [r["bpb"][d] for r in runs if r["kind"] == k and d in r["bpb"]]
            row.append(f"{np.mean(vals):.3f}" if vals else "-")
        lines.append(f"| {LABELS[k]} | " + " | ".join(row) + " |")
    # fertility / LETHE gap
    lines.append("\n## LETHE GAP (bytes/token, BPE)\n")
    fert = res["fertility"]
    en = fert.get("en", 1.0)
    lines.append("| lang | bytes/token | tokens/byte vs English |")
    lines.append("|---|---|---|")
    for l, v in fert.items():
        lines.append(f"| {l} | {v:.2f} | {en/v:.2f}x |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    res = load(args.results)
    fig_compression(res, FIG / "fig1_compression.png")
    fig_transfer_curve(res, FIG / "fig2_transfer_curve.png")
    fig_loss_to_loss(res, FIG / "fig3_loss_to_loss.png")
    fig_lethe_gap(res, FIG / "fig4_lethe_gap.png")
    (ROOT / "results" / "tables.md").write_text(tables(res))
    print("figures + tables written to", FIG)


if __name__ == "__main__":
    main()
