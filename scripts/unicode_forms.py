"""How often real Yorùbá, Igbo and Hausa text is not in composed Unicode (NFC),
and whether tokenizers that normalise their input keep the tone marks of text
as it is actually distributed.

Unicode lets "ọ́" be written composed (ọ + U+0301) or decomposed
(o + U+0323 + U+0301). The two look identical. DELPHI-0 shows that XLM-R and
NLLB-200 delete about a sixth of Yorùbá tone marks on fully decomposed input;
this script measures (1) how much raw text is not NFC, and (2) the loss on the
raw text itself, before any normalisation of ours.

    python scripts/unicode_forms.py --raw <work>/raw --out results/unicode_forms.json

Needs the raw AfriBERTa and FLORES-200 files that scripts/build_data.py downloads,
and the two tokenizer.json files (fetched from the Hugging Face Hub).
"""
from __future__ import annotations

import argparse
import json
import unicodedata as ud
from pathlib import Path

TONES = {"̀", "́", "̂", "̃", "̄", "̌"}
TOKENIZERS = {"XLM-R": "FacebookAI/xlm-roberta-base", "NLLB-200": "facebook/nllb-200-distilled-600M"}


def tone_count(t: str) -> int:
    return sum(c in TONES for c in ud.normalize("NFD", t))


def prevalence(path: Path, max_bytes: int = 200_000_000) -> dict:
    lines = non_nfc = toned = toned_non_nfc = 0
    seen = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            seen += len(line)
            if seen > max_bytes:
                break
            line = line.rstrip("\n")
            if not line:
                continue
            lines += 1
            bad = line != ud.normalize("NFC", line)
            has = tone_count(line) > 0
            non_nfc += bad
            toned += has
            toned_non_nfc += bad and has
    return {"lines": lines, "not_nfc": non_nfc / lines, "lines_with_tone_marks": toned / lines,
            "toned_lines_not_nfc": toned_non_nfc / max(1, toned)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    out = {"prevalence": {}, "roundtrip_as_distributed": {}}
    for lang in ("yoruba", "igbo", "hausa"):
        for split in ("train", "eval"):
            p = a.raw / "afriberta" / f"{lang}_{split}" / f"{split}.txt"
            if p.exists():
                out["prevalence"][f"afriberta_{lang}_{split}"] = prevalence(p)
    for code in ("yor_Latn", "ibo_Latn", "hau_Latn"):
        out["prevalence"][f"flores_{code}_devtest"] = prevalence(a.raw / "flores200_dataset" / "devtest" / f"{code}.devtest")

    for name, repo in TOKENIZERS.items():
        tk = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        for code in ("yor_Latn", "ibo_Latn"):
            raw = (a.raw / "flores200_dataset" / "devtest" / f"{code}.devtest").read_text(encoding="utf-8").split("\n")[:-1]
            for form in ("as_distributed", "nfd"):
                src = raw if form == "as_distributed" else [ud.normalize("NFD", s) for s in raw]
                dec = [tk.decode(e.ids, skip_special_tokens=True) for e in tk.encode_batch(src, add_special_tokens=False)]
                t0 = sum(map(tone_count, src))
                kept = sum(min(tone_count(b), tone_count(s)) for s, b in zip(src, dec))
                lost_sent = sum(tone_count(b) < tone_count(s) for s, b in zip(src, dec))
                out["roundtrip_as_distributed"][f"{name}/{code}/{form}"] = {
                    "tone_marks": t0, "tone_marks_kept": kept / max(1, t0),
                    "sentences_losing_a_tone_mark": lost_sent, "sentences": len(src)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k, v in out["prevalence"].items():
        print(f"{k:32s} not NFC {v['not_nfc']:.1%}  (toned lines not NFC {v['toned_lines_not_nfc']:.1%})")
    for k, v in out["roundtrip_as_distributed"].items():
        print(f"{k:32s} tone marks kept {v['tone_marks_kept']:.1%}  sentences losing one {v['sentences_losing_a_tone_mark']}/{v['sentences']}")


if __name__ == "__main__":
    main()
