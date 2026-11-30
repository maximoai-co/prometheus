"""Turn the run JSONs and the DELPHI-0 audit into tables, figures and summary.json.

    python scripts/analyze.py            # reads results/runs/*.json, results/delphi0.json

Every number the paper quotes is written to results/summary.json, and every table
to results/tables.md, so each claim can be traced to a key (see CHECKS.md).
Nothing here trains or tokenizes: it only aggregates what the runs recorded.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
FIG = ROOT / "figures"
OUT_MD = ROOT / "results" / "tables.md"
OUT_JSON = ROOT / "results" / "summary.json"

REPS = ["byte", "bpe", "moirai"]
SIZES = ["S", "M", "L"]
VARIANTS = ["moirai-local", "moirai-utf8"]   # MOIRAI ablations: per-sequence ratio loss; MOIRAI-U (post hoc)
LABEL = {"byte": "BYTE", "bpe": "BPE-8k", "moirai": "MOIRAI", "moirai-local": "MOIRAI-L", "moirai-utf8": "MOIRAI-U"}
# Validated categorical slots 1-3 (all-pairs safe, light surface): blue, orange, aqua.
# MOIRAI's variants share its blue and are told apart by line style or hatching, never by a new hue.
COLOR = {"moirai": "#2a78d6", "bpe": "#eb6834", "byte": "#1baf7a", "moirai-local": "#2a78d6", "moirai-utf8": "#2a78d6"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SEEN = ["en", "yo", "ha", "ig"]
UNSEEN_FL = ["sw", "zu", "so"]          # Latin-script, unseen in training
FAR = ["am"]                            # Ge'ez script, unseen in training
FLORES = ["en", "yo", "ha", "ig", "sw", "zu", "so", "am"]
INDOMAIN_UNSEEN = ["pcm", "sw", "am"]
NAME = {"en": "English", "yo": "Yorùbá", "ha": "Hausa", "ig": "Igbo", "sw": "Swahili", "zu": "Zulu",
        "so": "Somali", "am": "Amharic", "pcm": "Nigerian Pidgin"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "legend.frameon": False, "axes.titlesize": 10, "axes.titlecolor": INK,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


FULL_BOUNDARIES = (json.loads((ROOT / "results" / "boundaries_full.json").read_text())
                   if (ROOT / "results" / "boundaries_full.json").exists() else {})


def run_key(r):
    return f"{r['size']}-{r['rep']}{'-' + r['variant'] if r['variant'] else ''}-s{r['seed']}"


def mean_std(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def key(rec):
    return rec["rep"] + ("-" + rec["variant"] if rec["variant"] else "")


def load_runs():
    groups = defaultdict(list)
    for p in sorted(RUNS.glob("*.json")):
        r = json.loads(p.read_text())
        groups[(r["size"], key(r))].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["seed"])
    return groups


def avg(d: dict, langs, field="bpb"):
    return float(np.mean([d[l][field] for l in langs]))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def summarize_models(groups):
    S = {}
    for (size, k), runs in groups.items():
        fin = [r["final"] for r in runs]
        e = {"seeds": [r["seed"] for r in runs], "params": runs[0]["params"],
             "params_non_embedding": runs[0]["params_non_embedding"],
             "train_flops": mean_std([f["train_flops"] for f in fin])[0],
             "bytes_seen": mean_std([f["bytes_seen"] for f in fin])[0],
             "gpu": runs[0].get("gpu")}
        e["flores_bpb"] = {l: mean_std([f["flores"][l]["bpb"] for f in fin]) for l in FLORES}
        e["indomain_bpb"] = {l: mean_std([f["indomain"][l]["bpb"] for f in fin]) for l in SEEN + INDOMAIN_UNSEEN}
        e["flores_seen"] = mean_std([avg(f["flores"], SEEN) for f in fin])
        e["flores_unseen"] = mean_std([avg(f["flores"], UNSEEN_FL) for f in fin])
        e["flores_far"] = mean_std([avg(f["flores"], FAR) for f in fin])
        e["indomain_seen"] = mean_std([avg(f["indomain"], SEEN) for f in fin])
        e["indomain_unseen"] = mean_std([avg(f["indomain"], INDOMAIN_UNSEEN) for f in fin])
        # LETHE GAP: cost of a parallel sentence relative to English, per language.
        e["lethe"] = {}
        for l in FLORES:
            e["lethe"][l] = {
                "pos_per_sentence": mean_std([f["flores"][l]["pos_per_text"] for f in fin]),
                "bytes_per_pos": mean_std([f["flores"][l]["bytes_per_pos"] for f in fin]),
                "positions_vs_en": mean_std([f["flores"][l]["pos_per_text"] / f["flores"]["en"]["pos_per_text"] for f in fin]),
                "flops_vs_en": mean_std([f["flores"][l]["fwd_flops_per_text"] / f["flores"]["en"]["fwd_flops_per_text"] for f in fin]),
                "bits_vs_en": mean_std([f["flores"][l]["bits_per_text"] / f["flores"]["en"]["bits_per_text"] for f in fin]),
                "fwd_flops_per_sentence": mean_std([f["flores"][l]["fwd_flops_per_text"] for f in fin]),
            }
        if "orthography" in fin[0]:
            e["orthography"] = {}
            for lang, vs in fin[0]["orthography"].items():
                e["orthography"][lang] = {}
                for v in vs:
                    ratio = lambda f, fld: f["orthography"][lang][v][fld] / f["orthography"][lang]["nfc"][fld]  # noqa: E731
                    e["orthography"][lang][v] = {
                        "bits_vs_nfc": mean_std([ratio(f, "bits_per_text") for f in fin]),
                        "positions_vs_nfc": mean_std([ratio(f, "pos_per_text") for f in fin]),
                        "flops_vs_nfc": mean_std([ratio(f, "fwd_flops_per_text") for f in fin]),
                        "bpb": mean_std([f["orthography"][lang][v]["bpb"] for f in fin]),
                    }
        if "boundaries" in fin[0]:
            # Prefer statistics recomputed on all FLORES sentences (results/boundaries_full.json,
            # scripts/modal_grid.py::boundaries); the runs themselves measured 6 sentences per language.
            full = all(run_key(r) in FULL_BOUNDARIES for r in runs)
            src = [FULL_BOUNDARIES[run_key(r)] if full else r["final"]["boundaries"] for r in runs]
            langs_b = [l for l in fin[0]["boundaries"]]
            e["boundaries"] = {l: {m: mean_std([b[l][m] for b in src])
                                   for m in ("cuts_at_word_boundary", "cuts_inside_utf8_char",
                                             "combining_marks_starting_chunk", "bytes_per_chunk")}
                               for l in langs_b}
            e["boundaries_source"] = (f"all {src[0]['n_sentences']} kept FLORES sentences" if full
                                      else "first 6 FLORES sentences per language")
            e["examples"] = fin[0]["boundaries"]
        S[f"{size}/{k}"] = e
    return S


PAIRS = [("moirai", "byte"), ("moirai-utf8", "byte"), ("moirai-utf8", "moirai"), ("moirai-local", "moirai")]


def paired_deltas(groups, a_key="moirai", b_key="byte"):
    """A minus B, seed by seed. BYTE and every MOIRAI variant use the byte sampler
    with the same seed, so they train on identical batches: the difference is the model."""
    out = {}
    for size in SIZES:
        a, b = groups.get((size, a_key), []), groups.get((size, b_key), [])
        sa, sb = {r["seed"]: r for r in a}, {r["seed"]: r for r in b}
        common = sorted(set(sa) & set(sb))
        if not common:
            continue
        d = {}
        for name, langs in (("flores_seen", SEEN), ("flores_unseen", UNSEEN_FL), ("flores_far", FAR)):
            d[name] = mean_std([avg(sa[s]["final"]["flores"], langs) - avg(sb[s]["final"]["flores"], langs) for s in common])
        d["train_flops_ratio"] = float(np.mean([sa[s]["final"]["train_flops"] / sb[s]["final"]["train_flops"] for s in common]))
        d["seeds"] = common
        d["indomain_unseen"] = mean_std([avg(sa[s]["final"]["indomain"], INDOMAIN_UNSEEN) - avg(sb[s]["final"]["indomain"], INDOMAIN_UNSEEN) for s in common])
        d["by_language"] = {l: mean_std([sa[s]["final"]["flores"][l]["bpb"] - sb[s]["final"]["flores"][l]["bpb"] for s in common]) for l in FLORES}
        out[size] = d
    return out


def frontier_fit(S, rep, field):
    """Least-squares line of bpb against log10(train FLOPs) over sizes."""
    xs, ys = [], []
    for size in SIZES:
        e = S.get(f"{size}/{rep}")
        if e:
            xs.append(math.log10(e["train_flops"]))
            ys.append(e[field][0])
    if len(xs) < 2:
        return None
    a, b = np.polyfit(xs, ys, 1)
    return {"slope_per_decade": float(a), "intercept": float(b), "points": len(xs)}


def iso_flops(S, ref, target, field):
    """The reference model's loss at the target's training FLOPs, read off the
    reference's frontier by linear interpolation in log10(FLOPs). Points outside
    the reference's measured range are marked as extrapolated."""
    pts = sorted((math.log10(S[f"{z}/{ref}"]["train_flops"]), S[f"{z}/{ref}"][field][0])
                 for z in SIZES if f"{z}/{ref}" in S)
    out = {}
    for z in SIZES:
        e = S.get(f"{z}/{target}")
        if not e or len(pts) < 2:
            continue
        x = math.log10(e["train_flops"])
        i = max(0, min(len(pts) - 2, next((j - 1 for j, q in enumerate(pts) if q[0] >= x), len(pts) - 1)))
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        out[z] = {"target_bpb": e[field][0], "ref_bpb_at_same_flops": y, "gap": e[field][0] - y,
                  "extrapolated": not (pts[0][0] <= x <= pts[-1][0])}
    return out


def anamnesis(groups):
    """Loss-to-loss transfer: unseen-language loss as a function of seen-language
    loss, across every checkpoint of every run (checkpoint eval sets only, so all
    points share one evaluation set). A representation that transfers better has
    lower unseen loss at the same seen loss."""
    pts = defaultdict(list)
    for (size, k), runs in groups.items():
        for r in runs:
            for c in r["curve"][:-1]:          # the last point uses the larger final sets
                if c["step"] < 0.1 * r["steps"]:
                    continue                   # skip the warm-up transient
                pts[k].append((avg(c["indomain"], SEEN), avg(c["flores"], UNSEEN_FL), avg(c["flores"], FAR),
                               avg(c["indomain"], INDOMAIN_UNSEEN), size, r["seed"]))
    fits = {}
    for k, p in pts.items():
        p = np.array([q[:4] for q in p], dtype=float)
        if len(p) < 3:
            continue
        fits[k] = {"n_points": int(len(p))}
        for j, name in ((1, "flores_unseen"), (2, "flores_far"), (3, "indomain_unseen")):
            a, b = np.polyfit(p[:, 0], p[:, j], 1)
            fits[k][name] = {"slope": float(a), "intercept": float(b)}
    common = [fits[k] for k in REPS if k in fits]
    if len(common) == len(REPS):
        lo = max(min(q[0] for q in pts[k]) for k in REPS)
        hi = min(max(q[0] for q in pts[k]) for k in REPS)
        x0 = float((lo + hi) / 2) if hi > lo else float(lo)
        for k in REPS:
            for name in ("flores_unseen", "flores_far", "indomain_unseen"):
                f = fits[k][name]
                f["at_common_seen"] = f["slope"] * x0 + f["intercept"]
        fits["common_seen_bpb"] = x0
        fits["overlap_range"] = [float(lo), float(hi)]
    return fits, pts


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_frontier(S):
    panels = [("flores_seen", "Seen languages (en, yo, ha, ig)"),
              ("flores_unseen", "Unseen, Latin script (sw, zu, so)"),
              ("flores_far", "Unseen script: Amharic (Ge'ez)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (field, title) in zip(axes, panels):
        for rep in REPS:
            pts = [(S[f"{s}/{rep}"]["train_flops"], *S[f"{s}/{rep}"][field]) for s in SIZES if f"{s}/{rep}" in S]
            if not pts:
                continue
            x, y, e = map(np.array, zip(*pts))
            ax.plot(x, y, color=COLOR[rep], lw=2, zorder=2)
            ax.errorbar(x, y, yerr=e, fmt="o", ms=6, color=COLOR[rep], mec=SURF, mew=2, ecolor=COLOR[rep],
                        elinewidth=1, capsize=0, zorder=3, label=LABEL[rep])
            ax.annotate(LABEL[rep], (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training compute (FLOPs)")
    axes[0].set_ylabel("FLORES-200 bits per byte (lower is better)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig1_compute_frontier")


def fig_anamnesis(fits, pts):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, (j, name, title) in zip(axes, [(1, "flores_unseen", "Unseen Latin-script languages (FLORES)"),
                                           (3, "indomain_unseen", "Unseen in-domain (pcm, sw, am)")]):
        for rep in REPS:
            if rep not in pts:
                continue
            p = np.array([q[:4] for q in pts[rep]], dtype=float)
            ax.scatter(p[:, 0], p[:, j], s=10, color=COLOR[rep], alpha=0.45, lw=0)
            f = fits[rep][name]
            xs = np.linspace(p[:, 0].min(), p[:, 0].max(), 20)
            ax.plot(xs, f["slope"] * xs + f["intercept"], color=COLOR[rep], lw=2, label=LABEL[rep])
        if "common_seen_bpb" in fits:
            ax.axvline(fits["common_seen_bpb"], color=INK2, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Seen-language loss, in-domain (bits per byte)")
    axes[0].set_ylabel("Unseen-language loss (bits per byte)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_anamnesis_loss_to_loss")


def fig_lethe(S, size):
    langs = [l for l in FLORES if l != "en"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    w = 0.26
    for ax, (fld, title) in zip(axes, [("flops_vs_en", "Compute per sentence vs English"),
                                       ("bits_vs_en", "Bits per sentence vs English")]):
        for i, rep in enumerate(REPS):
            e = S.get(f"{size}/{rep}")
            if not e:
                continue
            ys = [e["lethe"][l][fld][0] for l in langs]
            ax.bar(np.arange(len(langs)) + (i - 1) * w, ys, width=w - 0.03, color=COLOR[rep], label=LABEL[rep],
                   zorder=2)
        ax.axhline(1.0, color=INK2, lw=0.8, zorder=1)
        ax.set_xticks(np.arange(len(langs)), [NAME[l] for l in langs], rotation=0, fontsize=8)
        ax.set_title(f"{title} (size {size})", loc="left")
    axes[0].set_ylabel("Ratio to English (1 = parity)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_lethe_gap")


def fig_ortho(S, size):
    rows = [("yo", "nfd"), ("yo", "notone"), ("yo", "ascii"), ("ig", "nfd"), ("ig", "ascii"), ("ha", "ascii")]
    lab = {"nfd": "NFD", "notone": "no tones", "ascii": "ASCII"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    w = 0.26
    for ax, (fld, title) in zip(axes, [("flops_vs_nfc", "Compute per sentence vs correct NFC text"),
                                       ("bits_vs_nfc", "Bits per sentence vs correct NFC text")]):
        for i, rep in enumerate(REPS):
            e = S.get(f"{size}/{rep}")
            if not e or "orthography" not in e:
                continue
            ys = [e["orthography"][l][v][fld][0] for l, v in rows]
            ax.bar(np.arange(len(rows)) + (i - 1) * w, ys, width=w - 0.03, color=COLOR[rep], label=LABEL[rep],
                   zorder=2)
        ax.axhline(1.0, color=INK2, lw=0.8, zorder=1)
        ax.set_xticks(np.arange(len(rows)), [f"{NAME[l]}\n{lab[v]}" for l, v in rows], fontsize=8)
        ax.set_title(f"{title} (size {size})", loc="left")
    axes[0].set_ylabel("Ratio to NFC (1 = no change)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_orthography")


def fig_delphi(D):
    T = D["tokenizers"]
    show = ["GPT-4o / o-series (o200k)", "Gemma 4", "NLLB-200"]
    cols = ["#2a78d6", "#eb6834", "#1baf7a"]
    codes = [c for c in D["languages"] if c != "eng_Latn"]
    order = sorted(codes, key=lambda c: T[show[0]]["langs"][c]["premium"])
    fig, ax = plt.subplots(figsize=(6.4, 11))
    y = np.arange(len(order))
    for lab, col in zip(show, cols):
        xs = [T[lab]["langs"][c]["premium"] for c in order]
        ax.scatter(xs, y, s=26, color=col, edgecolor=SURF, linewidth=1.5, zorder=3, label=lab)
    ax.axvline(1.0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 1.5, 2, 3, 5, 10], ["1×", "1.5×", "2×", "3×", "5×", "10×"])
    ax.set_yticks(y, [D["languages"][c] for c in order], fontsize=7.5)
    ax.set_ylim(-1, len(order))
    ax.set_xlabel("Tokens for the same 1,012 sentences, relative to English")
    ax.set_title("DELPHI-0: token premium on 56 African languages", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_delphi_premium")

    labs = [k for k, v in T.items() if "summary" in v and k != "Gemma 3"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True)
    order = sorted(labs, key=lambda k: T[k]["summary"]["median_premium"])
    yy = np.arange(len(order))
    vals = [("Median premium, 56 languages", [T[k]["summary"]["median_premium"] for k in order], "×", 1.0),
            ("Yorùbá tone-mark tax", [T[k]["summary"]["yoruba_tone_tax"] for k in order], "×", 1.0),
            ("Yorùbá NFD vs NFC tokens", [T[k]["ortho"]["yor_Latn"]["nfd"]["vs_nfc"] for k in order], "×", 1.0),
            ("Yorùbá tone marks kept, NFD input", [100 * T[k]["summary"]["yoruba_tone_marks_kept_nfd"] for k in order], "%", 100.0)]
    for ax, (title, xs, unit, ref) in zip(axes, vals):
        ax.barh(yy, xs, height=0.6, color="#2a78d6", zorder=2)
        for yv, xv in zip(yy, xs):
            ax.text(xv + 0.01 * max(xs), yv, f"{xv:.0f}{unit}" if unit == "%" else f"{xv:.2f}{unit}",
                    va="center", fontsize=7, color=INK2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURF, ec="none"))
        ax.axvline(ref, color=INK2, lw=0.8, zorder=1)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(xs) * 1.2)
        ax.tick_params(axis="y", left=False)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, [k.replace(" (ours)", " (Maximo, ours)") for k in order], fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_delphi_tokenizers")


def _variant_style(k):
    """MOIRAI-U is drawn in MOIRAI's blue as an open marker or hatched bar."""
    return dict(facecolor=SURF if k == "moirai-utf8" else COLOR[k], edgecolor=COLOR[k],
                hatch="////" if k == "moirai-utf8" else None)


def fig_compression(S, size):
    keys = [k for k in ("bpe", "moirai", "moirai-utf8") if f"{size}/{k}" in S]
    langs = FLORES[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, (fld, title, ref) in zip(axes, [("bytes_per_pos", "Bytes per main-network position (higher = fewer positions)", 1.0),
                                            ("positions_vs_en", "Positions per sentence relative to English", 1.0)]):
        for j, k in enumerate(keys):
            xs = [S[f"{size}/{k}"]["lethe"][l][fld][0] for l in langs]
            y = np.arange(len(langs)) + (j - 1) * 0.18
            st = _variant_style(k)
            ax.scatter(xs, y, s=46, marker="o", facecolor=st["facecolor"], edgecolor=st["edgecolor"],
                       linewidth=1.8 if k == "moirai-utf8" else 1.5, zorder=3, label=LABEL[k] + (" (post hoc)" if k == "moirai-utf8" else ""))
        if fld == "bytes_per_pos":
            ax.axvline(1.0, color=COLOR["byte"], lw=2, zorder=1, label="BYTE (always 1)")
        else:
            ax.axvline(1.0, color=INK2, lw=0.8, zorder=1)
            ax.set_xscale("log")
            ax.set_xticks([0.8, 1, 1.5, 2, 3, 5], ["0.8×", "1×", "1.5×", "2×", "3×", "5×"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", left=False)
    axes[0].set_yticks(np.arange(len(langs)), [NAME[l] + ("" if l in SEEN else "  (unseen)") for l in langs])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=4, fontsize=8, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle(f"Learned chunking keeps compressing languages it never saw (size {size}, FLORES-200)", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig7_compression_transfer")


def fig_boundaries(S, size):
    langs = [l for l in FLORES if l in S[f"{size}/moirai"]["boundaries"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    x = np.arange(len(langs))
    ys = [100 * S[f"{size}/moirai"]["boundaries"][l]["cuts_inside_utf8_char"][0] for l in langs]
    axes[0].bar(x, ys, width=0.6, color=COLOR["moirai"], zorder=2)
    for xi, yi in zip(x, ys):
        axes[0].text(xi, yi + 1.2, f"{yi:.0f}%" if yi >= 1 else f"{yi:.1f}%", ha="center", fontsize=7.5, color=INK2)
    axes[0].set_title(f"MOIRAI: chunks that start inside a character (size {size})", loc="left")
    axes[0].set_ylabel("% of chunks")
    w = 0.36
    for j, k in enumerate([k for k in ("moirai", "moirai-utf8") if f"{size}/{k}" in S]):
        st = _variant_style(k)
        vals = [100 * S[f"{size}/{k}"]["boundaries"][l]["cuts_at_word_boundary"][0] for l in langs]
        axes[1].bar(x + (j - 0.5) * w, vals, width=w - 0.04, facecolor=st["facecolor"], edgecolor=st["edgecolor"],
                    hatch=st["hatch"], linewidth=1.2, zorder=2, label=LABEL[k] + (" (post hoc)" if k == "moirai-utf8" else ""))
    axes[1].set_title(f"Chunks that start at a word edge (size {size})", loc="left")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, [NAME[l] for l in langs], fontsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig8_boundaries")


def fig_delphi_heatmap(D):
    T = D["tokenizers"]
    labs = [k for k in T if "summary" in T[k] and k != "Gemma 3"]
    labs = sorted(labs, key=lambda k: T[k]["summary"]["median_premium"])
    codes = [c for c in D["languages"] if c != "eng_Latn"]
    codes = sorted(codes, key=lambda c: np.median([T[k]["langs"][c]["premium"] for k in labs]))
    M = np.array([[T[k]["langs"][c]["premium"] for k in labs] for c in codes])
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", ramp)
    norm = LogNorm(vmin=1.0, vmax=10.5)
    fig, ax = plt.subplots(figsize=(10.5, 15.5))
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=6.3,
                    color="#ffffff" if norm(v) > 0.45 else INK)
    ax.set_xticks(np.arange(len(labs)), [k.replace(" (ours)", " (ours)").replace("GPT-4o / o-series (o200k)", "GPT-4o (o200k)")
                                         for k in labs], rotation=55, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(codes)), [D["languages"][c] for c in codes], fontsize=7.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(labs)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(codes)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, ticks=[1, 1.5, 2, 3, 5, 10])
    cb.ax.set_yticklabels(["1×", "1.5×", "2×", "3×", "5×", "10×"], fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("DELPHI-0: tokens for the same 1,012 sentences, relative to English\n"
                 "56 African languages (rows, sorted by median premium) × 16 tokenizers (columns, sorted by median)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig9_delphi_heatmap")


def fig_curves(groups, size):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    for ax, (langs, title) in zip(axes, [(SEEN, "Seen languages (FLORES subset)"), (UNSEEN_FL, "Unseen Latin-script languages (FLORES subset)")]):
        for k in REPS + ["moirai-utf8"]:
            runs = groups.get((size, k))
            if not runs:
                continue
            steps = [c["step"] for c in runs[0]["curve"][:-1]]
            ys = np.mean([[avg(c["flores"], langs) for c in r["curve"][:-1]] for r in runs], axis=0)
            xb = np.array(steps) * 64 * 512 / 1e6
            keep = xb >= 0.1 * xb.max()
            ax.plot(xb[keep], ys[keep], color=COLOR[k], lw=2, ls="--" if k == "moirai-utf8" else "-",
                    label=LABEL[k] + (" (post hoc)" if k == "moirai-utf8" else ""))
        ax.set_title(f"{title}, size {size}", loc="left")
        ax.set_xlabel("Training bytes (millions)")
    axes[0].set_ylabel("Bits per byte")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig10_learning_curves")


def fig_unicode(U):
    P = U["prevalence"]
    rows = [("flores_yor_Latn_devtest", "FLORES-200 Yorùbá"), ("flores_ibo_Latn_devtest", "FLORES-200 Igbo"),
            ("flores_hau_Latn_devtest", "FLORES-200 Hausa"), ("afriberta_yoruba_train", "AfriBERTa Yorùbá"),
            ("afriberta_igbo_train", "AfriBERTa Igbo"), ("afriberta_hausa_train", "AfriBERTa Hausa")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2))
    y = np.arange(len(rows))[::-1]
    vals = [100 * P[k]["not_nfc"] for k, _ in rows]
    axes[0].barh(y, vals, height=0.6, color=COLOR["moirai"], zorder=2)
    for yi, v in zip(y, vals):
        axes[0].text(v + 0.5, yi, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
    axes[0].set_yticks(y, [n for _, n in rows])
    axes[0].set_title("Lines not in composed Unicode (NFC)", loc="left")
    axes[0].set_xlim(0, 32)
    R = U["roundtrip_as_distributed"]
    items = [("XLM-R/yor_Latn/as_distributed", "XLM-R, as distributed"), ("XLM-R/yor_Latn/nfd", "XLM-R, NFD"),
             ("NLLB-200/yor_Latn/as_distributed", "NLLB-200, as distributed"), ("NLLB-200/yor_Latn/nfd", "NLLB-200, NFD")]
    y2 = np.arange(len(items))[::-1]
    v2 = [R[k]["sentences_losing_a_tone_mark"] for k, _ in items]
    axes[1].barh(y2, v2, height=0.6, color=COLOR["bpe"], zorder=2)
    for yi, v, (k, _) in zip(y2, v2, items):
        axes[1].text(v + 12, yi, f"{v} of 1,012  ({100 * R[k]['tone_marks_kept']:.1f}% of marks kept)", va="center", fontsize=8, color=INK2)
    axes[1].set_yticks(y2, [n for _, n in items])
    axes[1].set_xlim(0, 1300)
    axes[1].set_title("Yorùbá sentences losing a tone mark (round trip)", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", left=False)
    fig.tight_layout()
    save(fig, "fig11_unicode_forms")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def pm(ms, d=3):
    return f"{ms[0]:.{d}f} ± {ms[1]:.{d}f}"


def tables(S, deltas, fits, D, U=None, iso=None):
    md = ["# PROMETHEUS v2 result tables", "", "Generated by `scripts/analyze.py`. Mean ± standard deviation over seeds.", ""]
    md += ["## Table 1. Main results (FLORES-200 devtest, bits per byte)", "",
           "| size | model | params (non-emb.) | train FLOPs | seeds | seen (en yo ha ig) | unseen Latin (sw zu so) | Amharic | bytes / position (en) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for size in SIZES:
        for k in REPS + VARIANTS:
            e = S.get(f"{size}/{k}")
            if not e:
                continue
            md.append(f"| {size} | {LABEL[k]} | {e['params']/1e6:.1f}M ({e['params_non_embedding']/1e6:.1f}M) | "
                      f"{e['train_flops']:.2e} | {len(e['seeds'])} | {pm(e['flores_seen'])} | {pm(e['flores_unseen'])} | "
                      f"{pm(e['flores_far'])} | {e['lethe']['en']['bytes_per_pos'][0]:.2f} |")
    md += ["", "## Table 2. FLORES-200 bits per byte by language", "",
           "| size | model | " + " | ".join(NAME[l] for l in FLORES) + " |", "|---|---|" + "---|" * len(FLORES)]
    for size in SIZES:
        for k in REPS + VARIANTS:
            e = S.get(f"{size}/{k}")
            if e:
                md.append(f"| {size} | {LABEL[k]} | " + " | ".join(f"{e['flores_bpb'][l][0]:.3f}" for l in FLORES) + " |")
    md += ["", "## Table 3. In-domain held-out bits per byte", "",
           "| size | model | " + " | ".join(NAME[l] for l in SEEN + INDOMAIN_UNSEEN) + " |",
           "|---|---|" + "---|" * len(SEEN + INDOMAIN_UNSEEN)]
    for size in SIZES:
        for k in REPS + VARIANTS:
            e = S.get(f"{size}/{k}")
            if e:
                md.append(f"| {size} | {LABEL[k]} | " + " | ".join(f"{e['indomain_bpb'][l][0]:.3f}" for l in SEEN + INDOMAIN_UNSEEN) + " |")
    md += ["", "## Table 4. Paired differences by seed (identical training batches; negative = first model better)", "",
           "| comparison | size | seen | unseen Latin | Amharic | in-domain unseen | train FLOPs ratio |", "|---|---|---|---|---|---|---|"]
    for pair, dd in deltas.items():
        a, b = pair.split("_minus_")
        for size, d in dd.items():
            md.append(f"| {LABEL[a]} − {LABEL[b]} | {size} | {d['flores_seen'][0]:+.3f} ± {d['flores_seen'][1]:.3f} | "
                      f"{d['flores_unseen'][0]:+.3f} ± {d['flores_unseen'][1]:.3f} | {d['flores_far'][0]:+.3f} ± "
                      f"{d['flores_far'][1]:.3f} | {d['indomain_unseen'][0]:+.3f} ± {d['indomain_unseen'][1]:.3f} | "
                      f"{d['train_flops_ratio']:.2f} |")
    if "common_seen_bpb" in fits:
        md += ["", f"## Table 5. ANAMNESIS: predicted unseen loss at a common seen loss of {fits['common_seen_bpb']:.3f} bits/byte", "",
               "| model | checkpoints | FLORES unseen Latin | FLORES Amharic | in-domain unseen | slope (FLORES unseen) |",
               "|---|---|---|---|---|---|"]
        for k in REPS:
            f = fits[k]
            md.append(f"| {LABEL[k]} | {f['n_points']} | {f['flores_unseen']['at_common_seen']:.3f} | "
                      f"{f['flores_far']['at_common_seen']:.3f} | {f['indomain_unseen']['at_common_seen']:.3f} | "
                      f"{f['flores_unseen']['slope']:.2f} |")
    big = next((s for s in ("L", "M", "S") if f"{s}/moirai" in S), None)
    if big:
        cols = REPS + [k for k in ("moirai-utf8",) if f"{big}/{k}" in S]
        md += ["", f"## Table 6. LETHE GAP at size {big}: cost of the same sentence relative to English", "",
               "| language | " + " | ".join(f"{LABEL[k]} positions | {LABEL[k]} FLOPs | {LABEL[k]} bits" for k in cols) + " |",
               "|---|" + "---|" * (3 * len(cols))]
        for l in FLORES[1:]:
            row = []
            for k in cols:
                g = S[f"{big}/{k}"]["lethe"][l]
                row += [f"{g['positions_vs_en'][0]:.2f}", f"{g['flops_vs_en'][0]:.2f}", f"{g['bits_vs_en'][0]:.2f}"]
            md.append(f"| {NAME[l]} | " + " | ".join(row) + " |")
        if "orthography" in S[f"{big}/moirai"]:
            md += ["", f"## Table 7. Orthography stress test at size {big} (ratio to correct NFC text)", "",
                   "| language | variant | " + " | ".join(f"{LABEL[k]} FLOPs | {LABEL[k]} bits" for k in cols) + " |",
                   "|---|---|" + "---|" * (2 * len(cols))]
            for lang, vs in S[f"{big}/moirai"]["orthography"].items():
                for v in vs:
                    if v == "nfc":
                        continue
                    row = []
                    for k in cols:
                        o = S[f"{big}/{k}"]["orthography"][lang][v]
                        row += [f"{o['flops_vs_nfc'][0]:.2f}", f"{o['bits_vs_nfc'][0]:.2f}"]
                    md.append(f"| {NAME[lang]} | {v} | " + " | ".join(row) + " |")
        src = next((S[f"{z}/moirai"].get("boundaries_source") for z in SIZES if f"{z}/moirai" in S), "")
        md += ["", f"## Table 8. Where MOIRAI cuts (FLORES-200, {src}, seed mean)", "",
               "| size | model | language | bytes / chunk | cuts at a word edge | cuts inside a UTF-8 character | combining marks that start a chunk |",
               "|---|---|---|---|---|---|---|"]
        for k in ["moirai"] + VARIANTS:
            for size in SIZES:
                e = S.get(f"{size}/{k}")
                if e and "boundaries" in e:
                    for l, b in e["boundaries"].items():
                        md.append(f"| {size} | {LABEL[k]} | {NAME[l]} | {b['bytes_per_chunk'][0]:.2f} | {b['cuts_at_word_boundary'][0]:.1%} | "
                                  f"{b['cuts_inside_utf8_char'][0]:.1%} | {b['combining_marks_starting_chunk'][0]:.1%} |")
    if D:
        T = D["tokenizers"]
        md += ["", "## Table 9. DELPHI-0: frontier tokenizers on 56 African languages (FLORES-200 devtest, 1,012 sentences)", "",
               "Premium = tokens for the same sentences relative to English. Tone tax = tokens for correctly toned Yorùbá "
               "relative to the same text with tone marks removed.", "",
               "| tokenizer | median | mean | worst (language) | > 2× | Yorùbá | Hausa | Igbo | Swahili | Amharic | Yorùbá tone tax | Yorùbá NFD/NFC | Yorùbá tone marks kept (NFD input) | split non-ASCII chars, Amharic |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, v in sorted(T.items(), key=lambda kv: kv[1].get("summary", {}).get("median_premium", 99)):
            if "summary" not in v:
                md.append(f"| {lab} | skipped: {v.get('skipped', '')[:60]} |")
                continue
            s, L = v["summary"], v["langs"]
            md.append(f"| {lab} | {s['median_premium']:.2f}× | {s['mean_premium']:.2f}× | {s['max_premium']:.2f}× "
                      f"({D['languages'][s['max_premium_lang']]}) | {s['langs_over_2x']} | {L['yor_Latn']['premium']:.2f} | "
                      f"{L['hau_Latn']['premium']:.2f} | {L['ibo_Latn']['premium']:.2f} | {L['swh_Latn']['premium']:.2f} | "
                      f"{L['amh_Ethi']['premium']:.2f} | {s['yoruba_tone_tax']:.2f}× | {v['ortho']['yor_Latn']['nfd']['vs_nfc']:.2f}× | "
                      f"{s['yoruba_tone_marks_kept_nfd']:.1%} | {L['amh_Ethi']['split_nonascii']:.1%} |")
    if U:
        md += ["", "## Table 10. How much real text is not in composed Unicode (NFC)", "",
               "| source | lines | lines not NFC | lines with tone marks | toned lines not NFC |", "|---|---|---|---|---|"]
        for k, v in U["prevalence"].items():
            md.append(f"| {k} | {v['lines']:,} | {v['not_nfc']:.1%} | {v['lines_with_tone_marks']:.1%} | {v['toned_lines_not_nfc']:.1%} |")
        md += ["", "## Table 11. Tone marks that survive a tokenizer round trip (FLORES-200 devtest)", "",
               "| tokenizer / language / input form | tone marks | kept | sentences that lose one |", "|---|---|---|---|"]
        for k, v in U["roundtrip_as_distributed"].items():
            md.append(f"| {k} | {v['tone_marks']:,} | {v['tone_marks_kept']:.1%} | {v['sentences_losing_a_tone_mark']} of {v['sentences']} |")
    if big:
        cols = REPS + [k for k in ("moirai-utf8",) if f"{big}/{k}" in S]
        md += ["", f"## Table 12. Bytes per main-network position at size {big} (compression; higher = fewer positions)", "",
               "| language | " + " | ".join(LABEL[k] for k in cols) + " |", "|---|" + "---|" * len(cols)]
        for l in FLORES:
            md.append(f"| {NAME[l]} | " + " | ".join(f"{S[f'{big}/{k}']['lethe'][l]['bytes_per_pos'][0]:.2f}" for k in cols) + " |")
    if iso:
        md += ["", "## Table 13. Iso-FLOPs: each model against the BYTE and BPE frontiers at the same training compute", "",
               "Gap = model bits/byte minus the reference frontier's bits/byte at the model's training FLOPs "
               "(log-linear interpolation between sizes; * = extrapolated). Negative = model better.", "",
               "| model | size | reference | seen | unseen Latin | Amharic |", "|---|---|---|---|---|---|"]
        for (tgt, ref), byfield in iso.items():
            for z in SIZES:
                if z not in byfield["flores_seen"]:
                    continue
                cells = []
                for f in ("flores_seen", "flores_unseen", "flores_far"):
                    g = byfield[f][z]
                    cells.append(f"{g['gap']:+.3f}{'*' if g['extrapolated'] else ''}")
                md.append(f"| {LABEL[tgt]} | {z} | {LABEL[ref]} | " + " | ".join(cells) + " |")
    OUT_MD.write_text("\n".join(md) + "\n")


def delphi_extras(D):
    """Shared vocabularies (identical counts) and a per-language CSV."""
    T = {k: v for k, v in D["tokenizers"].items() if "langs" in v}
    sig = defaultdict(list)
    for k, v in T.items():
        sig[tuple(v["langs"][c]["tokens"] for c in D["languages"])].append(k)
    identical = [g for g in sig.values() if len(g) > 1]
    rows = ["code,language," + ",".join(f'"{k}"' for k in T)]
    for c, name in D["languages"].items():
        rows.append(f"{c},\"{name}\"," + ",".join(f"{T[k]['langs'][c]['premium']:.4f}" for k in T))
    (ROOT / "results" / "delphi0_premiums.csv").write_text("\n".join(rows) + "\n")
    best = {}
    for c in D["languages"]:
        if c == "eng_Latn":
            continue
        k = min(T, key=lambda k: T[k]["langs"][c]["premium"] if "(ours)" not in k else 99)
        best[c] = k
    from collections import Counter
    return {"identical_token_counts": identical, "best_tokenizer_count": dict(Counter(best.values()))}


def main() -> None:
    groups = load_runs()
    S = summarize_models(groups) if groups else {}
    deltas = {f"{a}_minus_{b}": d for a, b in PAIRS if (d := paired_deltas(groups, a, b))}
    fits, pts = anamnesis(groups) if groups else ({}, {})
    D = json.loads((ROOT / "results" / "delphi0.json").read_text()) if (ROOT / "results" / "delphi0.json").exists() else None
    U = json.loads((ROOT / "results" / "unicode_forms.json").read_text()) if (ROOT / "results" / "unicode_forms.json").exists() else None
    summary = {"models": S, "paired": deltas, "anamnesis": fits,
               "frontier": {rep: {f: frontier_fit(S, rep, f) for f in ("flores_seen", "flores_unseen", "flores_far")}
                            for rep in REPS + VARIANTS}}
    if U:
        summary["unicode_forms"] = U
    iso = {}
    for tgt in ["moirai", "moirai-utf8", "bpe", "byte"]:
        for ref in ["byte", "bpe"]:
            if tgt != ref and any(f"{z}/{tgt}" in S for z in SIZES):
                iso[(tgt, ref)] = {f: iso_flops(S, ref, tgt, f) for f in ("flores_seen", "flores_unseen", "flores_far")}
    summary["iso_flops"] = {f"{t}_vs_{r}": v for (t, r), v in iso.items()}
    if D:
        summary["delphi0"] = {k: v["summary"] for k, v in D["tokenizers"].items() if "summary" in v}
        summary["delphi0_extras"] = delphi_extras(D)
        fig_delphi(D)
        fig_delphi_heatmap(D)
    if U:
        fig_unicode(U)
    if S:
        fig_frontier(S)
        if fits and all(r in fits for r in REPS):
            fig_anamnesis(fits, pts)
        big = next((s for s in ("L", "M", "S") if f"{s}/moirai" in S and f"{s}/bpe" in S and f"{s}/byte" in S), None)
        if big:
            fig_lethe(S, big)
            fig_ortho(S, big)
            fig_compression(S, big)
            if "boundaries" in S.get(f"{big}/moirai", {}):
                fig_boundaries(S, big)
            fig_curves(groups, big)
    tables(S, deltas, fits, D, U, iso)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"runs: {sum(len(v) for v in groups.values())} in {len(groups)} groups -> {OUT_MD.name}, {OUT_JSON.name}, figures/")


if __name__ == "__main__":
    main()
