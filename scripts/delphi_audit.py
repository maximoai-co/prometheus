"""DELPHI-0: audit of frontier tokenizers on every African language in FLORES-200.

For each tokenizer and language we count tokens on the 1,012 parallel FLORES-200
devtest sentences (identical meaning in every language) and report:

  premium            tokens(lang) / tokens(English), on the same sentences
  bytes_per_token    UTF-8 bytes per token
  split_char_rate    share of characters cut across two or more tokens
  split_nonascii     the same, counted over non-ASCII characters only
  effective_context  English-equivalent size of a 128K-token window: 128K / premium

plus an orthography test for Yorùbá, Igbo and Hausa (NFC, NFD, tone marks
removed, ASCII-folded): how many more tokens correct spelling costs, and a
round-trip test (encode then decode) that counts how many tone marks and
under-dots survive the tokenizer, for composed (NFC) and decomposed (NFD) input.

Only tokenizer.json files are read (no model weights, no remote code). OpenAI
encodings come from tiktoken. Our own BPE tokenizers (trained on the PROMETHEUS
mix) are included as a control: they show the premium is a choice of training
data, not a property of the languages.

    python scripts/delphi_audit.py --data <processed_dir> --out results/delphi0.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prometheus.langs import FLORES_AFRICAN  # noqa: E402
from prometheus.textnorm import variant  # noqa: E402

# (label, family, source). source: ("tiktoken", encoding) | ("hf", [repo, fallback...]) | ("local", vocab)
TOKENIZERS = [
    ("GPT-4o / o-series (o200k)", "OpenAI", ("tiktoken", "o200k_base")),
    ("GPT-4 (cl100k)", "OpenAI", ("tiktoken", "cl100k_base")),
    ("Llama 3", "Meta", ("hf", ["unsloth/Llama-3.2-1B"])),
    ("Llama 4", "Meta", ("hf", ["unsloth/Llama-4-Scout-17B-16E-Instruct"])),
    ("Gemma 3", "Google", ("hf", ["unsloth/gemma-3-1b-it"])),
    ("Gemma 4", "Google", ("hf", ["google/gemma-4-E2B-it", "unsloth/gemma-4-E2B-it"])),
    ("Qwen3", "Alibaba", ("hf", ["Qwen/Qwen3-8B"])),
    ("Qwen3.5", "Alibaba", ("hf", ["Qwen/Qwen3.5-9B"])),
    ("DeepSeek-V3", "DeepSeek", ("hf", ["deepseek-ai/DeepSeek-V3"])),
    ("Mistral Nemo (Tekken)", "Mistral", ("hf", ["mistralai/Mistral-Nemo-Instruct-2407",
                                                  "unsloth/Mistral-Nemo-Instruct-2407"])),
    ("GLM-4.5", "Zhipu", ("hf", ["zai-org/GLM-4.5"])),
    ("SmolLM3", "Hugging Face", ("hf", ["HuggingFaceTB/SmolLM3-3B"])),
    ("BLOOM", "BigScience", ("hf", ["bigscience/bloom"])),
    ("XLM-R", "Meta", ("hf", ["FacebookAI/xlm-roberta-base"])),
    ("NLLB-200", "Meta", ("hf", ["facebook/nllb-200-distilled-600M"])),
    ("PROMETHEUS-BPE 8k (ours)", "Maximo AI", ("local", 8192)),
    ("PROMETHEUS-BPE 32k (ours)", "Maximo AI", ("local", 32768)),
]

FLORES_NAMES = {
    "eng_Latn": "English", "afr_Latn": "Afrikaans", "aka_Latn": "Akan", "amh_Ethi": "Amharic",
    "arz_Arab": "Egyptian Arabic", "ary_Arab": "Moroccan Arabic", "aeb_Arab": "Tunisian Arabic",
    "bam_Latn": "Bambara", "bem_Latn": "Bemba", "cjk_Latn": "Chokwe", "dik_Latn": "Southwestern Dinka",
    "dyu_Latn": "Dyula", "ewe_Latn": "Ewe", "fon_Latn": "Fon", "fuv_Latn": "Nigerian Fulfulde",
    "gaz_Latn": "West Central Oromo", "hau_Latn": "Hausa", "ibo_Latn": "Igbo", "kab_Latn": "Kabyle",
    "kam_Latn": "Kamba", "kbp_Latn": "Kabiyè", "kea_Latn": "Kabuverdianu", "kik_Latn": "Kikuyu",
    "kin_Latn": "Kinyarwanda", "kmb_Latn": "Kimbundu", "knc_Arab": "Central Kanuri (Arabic script)",
    "knc_Latn": "Central Kanuri (Latin script)", "kon_Latn": "Kikongo", "lin_Latn": "Lingala",
    "lua_Latn": "Luba-Kasai", "lug_Latn": "Ganda", "luo_Latn": "Luo", "mos_Latn": "Mossi",
    "nso_Latn": "Northern Sotho", "nus_Latn": "Nuer", "nya_Latn": "Nyanja", "plt_Latn": "Plateau Malagasy",
    "run_Latn": "Rundi", "sag_Latn": "Sango", "sna_Latn": "Shona", "som_Latn": "Somali",
    "sot_Latn": "Southern Sotho", "ssw_Latn": "Swati", "swh_Latn": "Swahili",
    "taq_Latn": "Tamasheq (Latin script)", "taq_Tfng": "Tamasheq (Tifinagh)", "tir_Ethi": "Tigrinya",
    "tsn_Latn": "Tswana", "tso_Latn": "Tsonga", "tum_Latn": "Tumbuka", "twi_Latn": "Twi",
    "tzm_Tfng": "Central Atlas Tamazight", "umb_Latn": "Umbundu", "wol_Latn": "Wolof", "xho_Latn": "Xhosa",
    "yor_Latn": "Yorùbá", "zul_Latn": "Zulu",
}
ORTHO = {"yor_Latn": ("nfc", "nfd", "notone", "ascii"),
         "ibo_Latn": ("nfc", "nfd", "notone", "ascii"),
         "hau_Latn": ("nfc", "nfd", "ascii")}
CONTEXT = 128_000
TONE_MARKS = {"\u0300", "\u0301", "\u0302", "\u0303", "\u0304", "\u030c"}   # grave, acute, circumflex, tilde, macron, caron
DOT_BELOW = "\u0323"


def mark_counts(text: str) -> tuple[int, int]:
    d = unicodedata.normalize("NFD", text)
    return sum(ch in TONE_MARKS for ch in d), d.count(DOT_BELOW)


class Tok:
    """Uniform interface: token count and character-split count per text."""

    def __init__(self, label, source, data: Path):
        self.label = label
        kind, arg = source
        self.kind = kind
        if kind == "tiktoken":
            import tiktoken
            self.enc = tiktoken.get_encoding(arg)
            self.origin = f"tiktoken:{arg}"
        else:
            from tokenizers import Tokenizer
            if kind == "local":
                path = data / "bpe" / f"bpe_{arg}.json"
                self.origin = f"local:bpe_{arg}.json"
            else:
                from huggingface_hub import hf_hub_download
                err = None
                for repo in arg:
                    try:
                        path = hf_hub_download(repo, "tokenizer.json")
                        self.origin = f"hf:{repo}"
                        break
                    except Exception as e:  # gated or missing: try the next mirror
                        err = e
                else:
                    raise RuntimeError(f"{label}: no tokenizer.json ({err})")
            self.tk = Tokenizer.from_file(str(path))
            self.tk.no_truncation()
            self.tk.no_padding()

    def roundtrip(self, texts: list[str]) -> dict:
        """Share of tone marks and under-dots that survive encode -> decode."""
        if self.kind == "tiktoken":
            dec = [self.enc.decode(ids) for ids in self.enc.encode_ordinary_batch(texts)]
        else:
            dec = [self.tk.decode(e.ids, skip_special_tokens=True)
                   for e in self.tk.encode_batch(texts, add_special_tokens=False)]
        t0 = d0 = t1 = d1 = 0
        for a, b in zip(texts, dec):
            ta, da = mark_counts(a)
            tb, db = mark_counts(b)
            t0, d0, t1, d1 = t0 + ta, d0 + da, t1 + min(tb, ta), d1 + min(db, da)
        exact = sum(unicodedata.normalize("NFC", " ".join(b.split())) == unicodedata.normalize("NFC", " ".join(a.split()))
                    for a, b in zip(texts, dec))
        return {"tone_marks": t0, "tone_marks_kept": t1 / max(1, t0), "dots_below": d0,
                "dots_below_kept": d1 / max(1, d0), "exact_roundtrip": exact / len(texts)}

    def stats(self, texts: list[str]) -> dict:
        n_tok = n_bytes = n_chars = n_split = n_na = n_na_split = 0
        if self.kind == "tiktoken":
            encs = self.enc.encode_ordinary_batch(texts)
            for t, ids in zip(texts, encs):
                b = t.encode("utf-8")
                bounds = np.cumsum([len(self.enc.decode_single_token_bytes(i)) for i in ids])[:-1]
                starts = np.cumsum([0] + [len(c.encode("utf-8")) for c in t])
                for k, ch in enumerate(t):
                    a, z = starts[k], starts[k + 1]
                    split = z - a > 1 and np.searchsorted(bounds, a, "right") < np.searchsorted(bounds, z, "left")
                    n_split += int(split)
                    if ord(ch) > 127:
                        n_na += 1
                        n_na_split += int(split)
                n_tok += len(ids)
                n_bytes += len(b)
                n_chars += len(t)
        else:
            encs = self.tk.encode_batch(texts, add_special_tokens=False)
            for t, e in zip(texts, encs):
                cover = np.zeros(len(t) + 1, dtype=np.int32)
                for s, z in e.offsets:
                    if z > s:
                        cover[s:z] += 1
                cover = cover[: len(t)]
                na = np.fromiter((ord(c) > 127 for c in t), dtype=bool, count=len(t))
                n_split += int((cover > 1).sum())
                n_na += int(na.sum())
                n_na_split += int(((cover > 1) & na).sum())
                n_tok += len(e.ids)
                n_bytes += len(t.encode("utf-8"))
                n_chars += len(t)
        return {"tokens": n_tok, "bytes": n_bytes, "chars": n_chars,
                "bytes_per_token": n_bytes / max(1, n_tok), "chars_per_token": n_chars / max(1, n_tok),
                "split_char_rate": n_split / max(1, n_chars), "split_nonascii": n_na_split / max(1, n_na),
                "nonascii_chars": n_na}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="devtest")
    a = ap.parse_args()

    codes = ["eng_Latn"] + FLORES_AFRICAN
    texts = {c: (a.data / "flores" / f"{c}.{a.split}").read_text(encoding="utf-8").split("\n")[:-1] for c in codes}
    n = {len(v) for v in texts.values()}
    assert len(n) == 1, f"FLORES files are not parallel: {n}"
    texts = {c: [variant(s, "nfc") for s in v] for c, v in texts.items()}

    out = {"split": a.split, "sentences": n.pop(), "languages": {c: FLORES_NAMES[c] for c in codes},
           "context_window": CONTEXT, "tokenizers": {}}
    for label, family, source in TOKENIZERS:
        t0 = time.time()
        try:
            tok = Tok(label, source, a.data)
        except Exception as e:
            print(f"SKIP {label}: {e}", flush=True)
            out["tokenizers"][label] = {"family": family, "skipped": str(e)[:300]}
            continue
        res = {"family": family, "origin": tok.origin, "langs": {}, "ortho": {}}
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
                res["ortho"][c][v] = {"tokens": st["tokens"], "vs_nfc": st["tokens"] / base,
                                      "premium": st["tokens"] / en}
        res["roundtrip"] = {c: {v: tok.roundtrip([variant(x, v) for x in texts[c]]) for v in ("nfc", "nfd")}
                            for c in ("yor_Latn", "ibo_Latn")}
        prem = np.array([res["langs"][c]["premium"] for c in FLORES_AFRICAN])
        res["summary"] = {
            "median_premium": float(np.median(prem)), "mean_premium": float(prem.mean()),
            "max_premium": float(prem.max()),
            "max_premium_lang": FLORES_AFRICAN[int(prem.argmax())],
            "langs_over_2x": int((prem > 2).sum()), "langs_over_3x": int((prem > 3).sum()),
            "yoruba_tone_tax": res["ortho"]["yor_Latn"]["nfc"]["tokens"] / res["ortho"]["yor_Latn"]["notone"]["tokens"],
            "yoruba_tone_marks_kept_nfc": res["roundtrip"]["yor_Latn"]["nfc"]["tone_marks_kept"],
            "yoruba_tone_marks_kept_nfd": res["roundtrip"]["yor_Latn"]["nfd"]["tone_marks_kept"],
        }
        out["tokenizers"][label] = res
        s = res["summary"]
        print(f"{label:28s} median {s['median_premium']:.2f}x  max {s['max_premium']:.2f}x "
              f"({FLORES_NAMES[s['max_premium_lang']]})  >2x: {s['langs_over_2x']}  "
              f"yo tone tax {s['yoruba_tone_tax']:.2f}  tones kept nfc/nfd "
              f"{s['yoruba_tone_marks_kept_nfc']:.1%}/{s['yoruba_tone_marks_kept_nfd']:.1%}  [{time.time()-t0:.0f}s]", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
