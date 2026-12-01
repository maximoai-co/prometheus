"""Audit a single new tokenizer under the exact DELPHI-0 protocol and update the live leaderboard.

Examples:
    # Audit a Hugging Face tokenizer and rebuild the leaderboard
    python scripts/add_tokenizer.py \
      --name "Model X" \
      --family "Lab" \
      --hf "org/model-x" \
      --category recent_llm \
      --data /path/to/processed_data

    # Audit a tiktoken encoding and publish updated leaderboard + dataset to Hugging Face
    python scripts/add_tokenizer.py \
      --name "New Encoding" \
      --family "OpenAI" \
      --tiktoken o200k_base \
      --data /path/to/processed_data \
      --publish-hf
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prometheus.langs import FLORES_AFRICAN  # noqa: E402
from prometheus.textnorm import variant  # noqa: E402
from delphi_audit import CONTEXT, FLORES_NAMES, ORTHO, Tok  # noqa: E402
import build_leaderboard  # noqa: E402


def load_flores_texts(data_dir: Path, split: str) -> dict[str, list[str]]:
    codes = ["eng_Latn"] + FLORES_AFRICAN
    flores_dir = data_dir / "flores"
    missing = [c for c in codes if not (flores_dir / f"{c}.{split}").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} FLORES-200 {split} files in {flores_dir} "
            f"(first: {missing[0]}). Rebuild them first with:\n"
            f"  python scripts/build_data.py --raw <raw> --out {data_dir} --fetch"
        )
    texts = {
        c: (flores_dir / f"{c}.{split}").read_text(encoding="utf-8").split("\n")[:-1]
        for c in codes
    }
    lengths = {len(v) for v in texts.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"FLORES files are not parallel: {lengths}")
    return {c: [variant(s, "nfc") for s in v] for c, v in texts.items()}


def audit_one(
    name: str,
    family: str,
    source: tuple[str, object],
    category: str,
    data_dir: Path,
    texts: dict[str, list[str]],
) -> dict:
    codes = ["eng_Latn"] + FLORES_AFRICAN
    tok = Tok(name, source, data_dir)
    res: dict = {
        "family": family,
        "category": category,
        "origin": tok.origin,
        "added_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "langs": {},
        "ortho": {},
    }
    for c in codes:
        res["langs"][c] = tok.stats(texts[c])
    en = res["langs"]["eng_Latn"]["tokens"]
    for c, r in res["langs"].items():
        r["premium"] = r["tokens"] / en
        r["effective_context"] = CONTEXT / r["premium"]
    for c, vs in ORTHO.items():
        base = res["langs"][c]["tokens"]
        res["ortho"][c] = {}
        for v in vs:
            st = tok.stats([variant(s, v) for s in texts[c]])
            res["ortho"][c][v] = {
                "tokens": st["tokens"],
                "vs_nfc": st["tokens"] / base,
                "premium": st["tokens"] / en,
            }
    res["roundtrip"] = {
        c: {v: tok.roundtrip([variant(x, v) for x in texts[c]]) for v in ("nfc", "nfd")}
        for c in ("yor_Latn", "ibo_Latn")
    }
    prem = np.array([res["langs"][c]["premium"] for c in FLORES_AFRICAN])
    res["summary"] = {
        "median_premium": float(np.median(prem)),
        "mean_premium": float(prem.mean()),
        "max_premium": float(prem.max()),
        "max_premium_lang": FLORES_AFRICAN[int(prem.argmax())],
        "langs_over_2x": int((prem > 2).sum()),
        "langs_over_3x": int((prem > 3).sum()),
        "yoruba_tone_tax": res["ortho"]["yor_Latn"]["nfc"]["tokens"]
        / res["ortho"]["yor_Latn"]["notone"]["tokens"],
        "yoruba_tone_marks_kept_nfc": res["roundtrip"]["yor_Latn"]["nfc"]["tone_marks_kept"],
        "yoruba_tone_marks_kept_nfd": res["roundtrip"]["yor_Latn"]["nfd"]["tone_marks_kept"],
    }
    return res


def regenerate_premiums_csv(delphi: dict, csv_path: Path) -> None:
    toks = {k: v for k, v in delphi["tokenizers"].items() if "langs" in v}
    names = list(toks.keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["language_code", "language", "script"] + names)
        for code, lang_name in delphi["languages"].items():
            script = code.split("_")[1] if "_" in code else "Latn"
            row = [code, lang_name, script] + [
                f"{toks[n]['langs'][code]['premium']:.4f}" for n in names
            ]
            w.writerow(row)


def publish_hf(org: str = "maximoai-co") -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        repo_id=f"{org}/delphi-leaderboard",
        repo_type="space",
        folder_path=str(ROOT / "leaderboard"),
        commit_message="Update DELPHI live leaderboard data",
    )
    api.upload_file(
        path_or_fileobj=str(ROOT / "results" / "delphi0.json"),
        path_in_repo="delphi0.json",
        repo_id=f"{org}/delphi-0",
        repo_type="dataset",
        commit_message="Update DELPHI-0 results JSON with new tokenizer",
    )
    print(f"published updated leaderboard to {org}/delphi-leaderboard and {org}/delphi-0")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit a new tokenizer under DELPHI-0 and update the live leaderboard.")
    ap.add_argument("--name", required=True, help="Display name (e.g. 'Claude 4' or 'Llama 5')")
    ap.add_argument("--family", required=True, help="Developer/lab name (e.g. 'Meta', 'OpenAI')")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", nargs="+", help="One or more Hugging Face repo IDs containing tokenizer.json")
    src.add_argument("--tiktoken", help="tiktoken encoding name (e.g. o200k_base)")
    ap.add_argument(
        "--category",
        default="recent_llm",
        choices=["recent_llm", "multilingual", "control"],
        help="Leaderboard group (default: recent_llm)",
    )
    ap.add_argument("--data", type=Path, required=True, help="Processed data dir containing flores/*.devtest")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--delphi-json", type=Path, default=ROOT / "results" / "delphi0.json")
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing entry with the same --name")
    ap.add_argument("--publish-hf", action="store_true", help="Push updated leaderboard Space + dataset JSON to HF")
    args = ap.parse_args()

    delphi = json.loads(args.delphi_json.read_text(encoding="utf-8"))
    if args.name in delphi["tokenizers"] and not args.overwrite:
        raise SystemExit(f"Tokenizer '{args.name}' already exists in {args.delphi_json}. Pass --overwrite to replace.")

    source = ("tiktoken", args.tiktoken) if args.tiktoken else ("hf", args.hf)
    t0 = time.time()
    texts = load_flores_texts(args.data, args.split)
    res = audit_one(args.name, args.family, source, args.category, args.data, texts)

    delphi["tokenizers"][args.name] = res
    args.delphi_json.write_text(json.dumps(delphi, ensure_ascii=False, indent=1), encoding="utf-8")
    regenerate_premiums_csv(delphi, ROOT / "results" / "delphi0_premiums.csv")
    build_leaderboard.build()

    s = res["summary"]
    L = res["langs"]
    print(f"\nAudited '{args.name}' ({res['origin']}) in {time.time() - t0:.1f}s:")
    print(
        f"  Median African language: {s['median_premium']:.2f}x EN | "
        f"Mean: {s['mean_premium']:.2f}x | >2x: {s['langs_over_2x']}/56 | "
        f"Worst: {s['max_premium']:.2f}x ({FLORES_NAMES[s['max_premium_lang']]})"
    )
    print(
        f"  Yorùbá: {L['yor_Latn']['premium']:.2f}x | Hausa: {L['hau_Latn']['premium']:.2f}x | "
        f"Igbo: {L['ibo_Latn']['premium']:.2f}x | Swahili: {L['swh_Latn']['premium']:.2f}x | "
        f"Amharic: {L['amh_Ethi']['premium']:.2f}x"
    )
    print(
        f"  Yorùbá tone tax: {s['yoruba_tone_tax']:.2f}x | "
        f"NFD vs NFC: {res['ortho']['yor_Latn']['nfd']['vs_nfc']:.2f}x | "
        f"Tones kept NFC/NFD: {s['yoruba_tone_marks_kept_nfc']:.1%}/{s['yoruba_tone_marks_kept_nfd']:.1%}"
    )

    if args.publish_hf:
        publish_hf()


if __name__ == "__main__":
    main()
