"""Build the DELPHI Live Leaderboard data bundle and Markdown summary.

Reads results/delphi0.json and results/unicode_forms.json directly so every
displayed metric matches the paper and CHECKS.md with zero hand-typed numbers.

    python scripts/build_leaderboard.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prometheus.langs import FLORES_AFRICAN, FLORES_NIGERIAN  # noqa: E402

RESULTS = ROOT / "results"
OUT_DIR = ROOT / "leaderboard"

SCRIPT_NAMES = {
    "Latn": "Latin",
    "Ethi": "Ethiopic (Ge'ez)",
    "Arab": "Arabic",
    "Tfng": "Tifinagh",
}

RECENT_LLMS = {
    "GPT-4o / o-series (o200k)",
    "GPT-4 (cl100k)",
    "Llama 3",
    "Llama 4",
    "Gemma 3",
    "Gemma 4",
    "Qwen3",
    "Qwen3.5",
    "DeepSeek-V3",
    "Mistral Nemo (Tekken)",
    "GLM-4.5",
    "SmolLM3",
}
MULTILINGUAL_ENCODERS = {"BLOOM", "XLM-R", "NLLB-200"}
TRAINED_CONTROLS = {"PROMETHEUS-BPE 8k (ours)", "PROMETHEUS-BPE 32k (ours)"}

CATEGORY_LABELS = {
    "recent_llm": "Recent LLM",
    "multilingual": "Multilingual",
    "control": "Trained Control",
}


def classify_tokenizer(name: str, entry: dict) -> str:
    if entry.get("category") in CATEGORY_LABELS:
        return entry["category"]
    if name in RECENT_LLMS:
        return "recent_llm"
    if name in MULTILINGUAL_ENCODERS:
        return "multilingual"
    if name in TRAINED_CONTROLS or entry.get("family") == "Maximo AI":
        return "control"
    return "recent_llm"


def detect_equivalences(tokenizers: dict) -> dict[str, str]:
    """Detect tokenizers with identical or near-identical counts across all 57 languages."""
    names = list(tokenizers.keys())
    notes: dict[str, str] = {}
    for i, a in enumerate(names):
        if "langs" not in tokenizers[a]:
            continue
        la = tokenizers[a]["langs"]
        for b in names[i + 1 :]:
            if "langs" not in tokenizers[b]:
                continue
            lb = tokenizers[b]["langs"]
            diffs = [
                (code, abs(la[code]["tokens"] - lb[code]["tokens"]))
                for code in la
                if code in lb and la[code]["tokens"] != lb[code]["tokens"]
            ]
            if len(diffs) == 0:
                notes[a] = f"Identical token counts to {b} across all {len(la)} languages"
                notes[b] = f"Identical token counts to {a} across all {len(la)} languages"
            elif len(diffs) == 1 and diffs[0][1] <= 5:
                code, delta = diffs[0]
                notes[a] = f"Differs from {b} by {delta} token on {code} only"
                notes[b] = f"Differs from {a} by {delta} token on {code} only"
    return notes


def build() -> dict:
    delphi = json.loads((RESULTS / "delphi0.json").read_text(encoding="utf-8"))
    unicode_forms = json.loads((RESULTS / "unicode_forms.json").read_text(encoding="utf-8"))

    raw_toks = {k: v for k, v in delphi["tokenizers"].items() if "langs" in v}
    eq_notes = detect_equivalences(raw_toks)
    nigerian_set = set(FLORES_NIGERIAN)
    african_set = set(FLORES_AFRICAN)

    languages = []
    for code, name in delphi["languages"].items():
        script = code.split("_")[1] if "_" in code else "Latn"
        languages.append(
            {
                "code": code,
                "name": name,
                "script": script,
                "script_name": SCRIPT_NAMES.get(script, script),
                "is_african": code in african_set,
                "is_nigerian": code in nigerian_set,
            }
        )

    tok_rows = []
    for name, entry in raw_toks.items():
        cat = classify_tokenizer(name, entry)
        s = entry["summary"]
        langs = entry["langs"]
        en = langs["eng_Latn"]
        ortho = entry.get("ortho", {})
        rt = entry.get("roundtrip", {})

        yo_nfd_vs_nfc = ortho.get("yor_Latn", {}).get("nfd", {}).get("vs_nfc")
        yo_ascii_vs_nfc = ortho.get("yor_Latn", {}).get("ascii", {}).get("vs_nfc")
        ig_nfd_vs_nfc = ortho.get("ibo_Latn", {}).get("nfd", {}).get("vs_nfc")
        ha_nfd_vs_nfc = ortho.get("hau_Latn", {}).get("nfd", {}).get("vs_nfc")
        max_code = s["max_premium_lang"]

        compact_langs = {}
        for code, st in langs.items():
            compact_langs[code] = {
                "premium": round(st["premium"], 4),
                "tokens": int(st["tokens"]),
                "bytes_per_token": round(st["bytes_per_token"], 4),
                "chars_per_token": round(st["chars_per_token"], 4),
                "split_char_rate": round(st["split_char_rate"], 4),
                "split_nonascii": round(st["split_nonascii"], 4),
                "effective_context": round(st["effective_context"], 1),
            }

        tok_rows.append(
            {
                "name": name,
                "family": entry["family"],
                "category": cat,
                "category_label": CATEGORY_LABELS[cat],
                "origin": entry["origin"],
                "added_date": entry.get("added_date", "2026-12-01"),
                "equivalence_note": eq_notes.get(name, ""),
                "summary": {
                    "median_premium": round(s["median_premium"], 4),
                    "mean_premium": round(s["mean_premium"], 4),
                    "max_premium": round(s["max_premium"], 4),
                    "max_premium_lang": max_code,
                    "max_premium_lang_name": delphi["languages"].get(max_code, max_code),
                    "langs_over_2x": int(s["langs_over_2x"]),
                    "langs_over_3x": int(s["langs_over_3x"]),
                    "en_tokens": int(en["tokens"]),
                    "en_bytes_per_token": round(en["bytes_per_token"], 4),
                    "yoruba_premium": round(langs["yor_Latn"]["premium"], 4),
                    "hausa_premium": round(langs["hau_Latn"]["premium"], 4),
                    "igbo_premium": round(langs["ibo_Latn"]["premium"], 4),
                    "swahili_premium": round(langs["swh_Latn"]["premium"], 4),
                    "amharic_premium": round(langs["amh_Ethi"]["premium"], 4),
                    "yoruba_tone_tax": round(s["yoruba_tone_tax"], 4),
                    "yoruba_nfd_vs_nfc": round(yo_nfd_vs_nfc, 4) if yo_nfd_vs_nfc is not None else None,
                    "yoruba_ascii_vs_nfc": round(yo_ascii_vs_nfc, 4) if yo_ascii_vs_nfc is not None else None,
                    "igbo_nfd_vs_nfc": round(ig_nfd_vs_nfc, 4) if ig_nfd_vs_nfc is not None else None,
                    "hausa_nfd_vs_nfc": round(ha_nfd_vs_nfc, 4) if ha_nfd_vs_nfc is not None else None,
                    "yoruba_tone_marks_kept_nfc": round(s["yoruba_tone_marks_kept_nfc"], 4),
                    "yoruba_tone_marks_kept_nfd": round(s["yoruba_tone_marks_kept_nfd"], 4),
                    "nfd_drops_tones": bool(s["yoruba_tone_marks_kept_nfd"] < 0.99),
                    "nfd_cheaper_because_drops_tones": bool(
                        yo_nfd_vs_nfc is not None and yo_nfd_vs_nfc < 1.0 and s["yoruba_tone_marks_kept_nfd"] < 0.99
                    ),
                    "yoruba_exact_roundtrip_nfc": round(rt["yor_Latn"]["nfc"]["exact_roundtrip"], 4)
                    if "yor_Latn" in rt
                    else None,
                    "yoruba_exact_roundtrip_nfd": round(rt["yor_Latn"]["nfd"]["exact_roundtrip"], 4)
                    if "yor_Latn" in rt
                    else None,
                    "igbo_tone_marks_kept_nfd": round(rt["ibo_Latn"]["nfd"]["tone_marks_kept"], 4)
                    if "ibo_Latn" in rt
                    else None,
                },
                "ortho": {
                    lc: {
                        form: {
                            "tokens": int(fv["tokens"]),
                            "vs_nfc": round(fv["vs_nfc"], 4),
                            "premium": round(fv["premium"], 4),
                        }
                        for form, fv in forms.items()
                    }
                    for lc, forms in ortho.items()
                },
                "roundtrip": {
                    lc: {
                        form: {
                            "tone_marks": int(rv["tone_marks"]),
                            "tone_marks_kept": round(rv["tone_marks_kept"], 4),
                            "dots_below": int(rv.get("dots_below", 0)),
                            "dots_below_kept": round(rv["dots_below_kept"], 4)
                            if rv.get("dots_below_kept") is not None
                            else None,
                            "exact_roundtrip": round(rv["exact_roundtrip"], 4),
                        }
                        for form, rv in forms.items()
                    }
                    for lc, forms in rt.items()
                },
                "langs": compact_langs,
            }
        )

    tok_rows.sort(key=lambda r: (r["summary"]["median_premium"], r["name"]))

    # Verify core published invariants against delphi0.json
    by_name = {r["name"]: r for r in tok_rows}
    if "GPT-4o / o-series (o200k)" in by_name:
        o200k = by_name["GPT-4o / o-series (o200k)"]
        assert abs(o200k["summary"]["median_premium"] - 1.821) < 0.002, o200k["summary"]["median_premium"]
        assert o200k["summary"]["langs_over_2x"] == 18, o200k["summary"]["langs_over_2x"]
        assert abs(o200k["summary"]["max_premium"] - 10.21) < 0.02, o200k["summary"]["max_premium"]
    if "XLM-R" in by_name:
        assert abs(by_name["XLM-R"]["summary"]["yoruba_tone_marks_kept_nfd"] - 0.8262) < 0.002
    if "NLLB-200" in by_name:
        assert abs(by_name["NLLB-200"]["summary"]["yoruba_tone_marks_kept_nfd"] - 0.8296) < 0.002

    recent_medians = [r["summary"]["median_premium"] for r in tok_rows if r["category"] == "recent_llm"]
    tone_taxes_excl_bloom = [
        r["summary"]["yoruba_tone_tax"] for r in tok_rows if r["name"] != "BLOOM"
    ]
    nfd_max = max(
        (r["summary"]["yoruba_nfd_vs_nfc"] or 0.0) for r in tok_rows
    )

    tone_examples_path = RESULTS / "tone_examples.json"
    tone_examples = json.loads(tone_examples_path.read_text(encoding="utf-8")) if tone_examples_path.exists() else None

    payload = {
        "meta": {
            "benchmark": "DELPHI-0",
            "version": "2.0",
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "split": delphi["split"],
            "sentences": int(delphi["sentences"]),
            "african_languages": len(FLORES_AFRICAN),
            "total_languages": len(languages),
            "context_window": int(delphi["context_window"]),
            "tokenizer_count": len(tok_rows),
            "recent_llm_count": sum(1 for r in tok_rows if r["category"] == "recent_llm"),
            "recent_llm_median_min": round(min(recent_medians), 4) if recent_medians else None,
            "recent_llm_median_max": round(max(recent_medians), 4) if recent_medians else None,
            "yoruba_tone_tax_min": round(min(tone_taxes_excl_bloom), 4),
            "yoruba_tone_tax_max": round(max(tone_taxes_excl_bloom), 4),
            "yoruba_nfd_tax_max": round(nfd_max, 4),
            "flores_yoruba_not_nfc": round(
                unicode_forms["prevalence"]["flores_yor_Latn_devtest"]["not_nfc"], 4
            ),
            "links": {
                "space": "https://huggingface.co/spaces/maximoai-co/delphi-leaderboard",
                "dataset": "https://huggingface.co/datasets/maximoai-co/delphi-0",
                "github": "https://github.com/maximoai-co/prometheus",
                "paper": "https://github.com/maximoai-co/prometheus/blob/main/paper/prometheus_v2.pdf",
                "checks": "https://github.com/maximoai-co/prometheus/blob/main/CHECKS.md",
                "errata": "https://github.com/maximoai-co/prometheus/blob/main/ERRATA.md",
                "submit_issue": "https://github.com/maximoai-co/prometheus/issues/new?template=submit-tokenizer.yml",
                "models": "https://huggingface.co/maximoai-co/prometheus-v2-models",
                "orcid": "https://orcid.org/0009-0001-3020-1941",
                "maximo": "https://maximoai.co",
            },
        },
        "languages": languages,
        "tokenizers": tok_rows,
        "unicode_forms": unicode_forms,
        "tone_examples": tone_examples,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "data.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    write_markdown(payload)
    print(
        f"wrote {out_json} ({out_json.stat().st_size:,} bytes; "
        f"{len(tok_rows)} tokenizers x {len(languages)} languages)"
    )
    return payload


def write_markdown(payload: dict) -> None:
    m = payload["meta"]
    lines = [
        "# DELPHI-0 Live Leaderboard",
        "",
        f"**Living benchmark of what LLM tokenizers charge all {m['african_languages']} African languages in FLORES-200** "
        f"(plus English, {m['sentences']:,} parallel devtest sentences, NFC-normalised, special tokens excluded).",
        "",
        f"- **Interactive Leaderboard:** [{m['links']['space']}]({m['links']['space']})",
        f"- **Submit a new tokenizer:** [Open a tokenizer submission issue]({m['links']['submit_issue']}) or run `python scripts/add_tokenizer.py`",
        f"- **Dataset & raw counts:** [{m['links']['dataset']}]({m['links']['dataset']})",
        f"- **Paper (PROMETHEUS v2):** [prometheus_v2.pdf]({m['links']['paper']})",
        f"- **Last updated:** {m['updated_utc']} ({m['tokenizer_count']} tokenizers audited)",
        "",
        "## Summary table (sorted by median African language premium vs. English)",
        "",
        "| Rank | Tokenizer | Developer | Group | Median vs. EN | Mean vs. EN | Worst language | >2× langs | Yorùbá tone tax | Yorùbá NFD vs. NFC | NFD tones kept |",
        "|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for idx, t in enumerate(payload["tokenizers"], 1):
        s = t["summary"]
        nfd_str = f"{s['yoruba_nfd_vs_nfc']:.2f}×" if s["yoruba_nfd_vs_nfc"] is not None else "—"
        lines.append(
            f"| {idx} | **{t['name']}** | {t['family']} | {t['category_label']} | "
            f"**{s['median_premium']:.2f}×** | {s['mean_premium']:.2f}× | "
            f"{s['max_premium']:.2f}× ({s['max_premium_lang_name']}) | "
            f"{s['langs_over_2x']}/{m['african_languages']} | "
            f"{s['yoruba_tone_tax']:.2f}× | {nfd_str} | "
            f"{s['yoruba_tone_marks_kept_nfd'] * 100:.1f}% |"
        )

    lines += [
        "",
        "## How to submit a new tokenizer",
        "",
        "Whenever a lab ships a new model or tokenizer, anyone can submit it for inclusion:",
        "",
        f"1. **GitHub Issue (easiest):** Fill out the [Submit a Tokenizer]({m['links']['submit_issue']}) form with the Hugging Face repo ID (containing `tokenizer.json`) or `tiktoken` encoding name.",
        "2. **Pull Request (fastest):** Run the exact pinned protocol locally and open a PR:",
        "",
        "```bash",
        "python scripts/add_tokenizer.py \\",
        "  --name \"Model Name\" \\",
        "  --family \"Organization\" \\",
        "  --hf \"org/model-repo\" \\",
        "  --category recent_llm \\",
        "  --data /path/to/processed_flores",
        "```",
        "",
        "The script audits the tokenizer on all 56 African languages + English, runs the Yorùbá/Igbo/Hausa orthography and round-trip tone-mark checks, appends the result to `results/delphi0.json`, updates `results/delphi0_premiums.csv`, and rebuilds `leaderboard/data.json` and this file.",
        "",
        "## Protocol guarantees",
        "",
        "- **Parallel meaning:** Every tokenizer is evaluated on the exact same 1,012 FLORES-200 `devtest` sentences translated from the same English source.",
        "- **Normalization:** Main premium counts use Unicode NFC; orthography tests explicitly compare NFC, NFD, tone-stripped, and ASCII-folded forms.",
        "- **No special tokens:** Counts measure raw text tokens only (`add_special_tokens=False` / `encode_ordinary_batch`).",
        "- **Absolute counts preserved:** Because premiums are ratios to each tokenizer's own English count, `results/delphi0.json` and the interactive leaderboard always expose raw token totals alongside premiums.",
        "",
    ]
    md_path = ROOT / "LEADERBOARD.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    build()
