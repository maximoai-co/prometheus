"""Build the PROMETHEUS v2 corpora from pinned public sources.

Sources (pinned revisions, downloaded by `--fetch`):
  * English  : AllenAI C4, en/c4-validation.00000-of-00008.json.gz      (ODC-BY)
               huggingface.co/datasets/allenai/c4 @ 1588ec454efa1a09f29cd18ddd04fe05fc8653a2
  * Yorùbá, Hausa, Igbo (train + eval), Pidgin, Swahili, Amharic (eval):
               AfriBERTa corpus (Ogueji et al., 2021)                    (Apache-2.0)
               huggingface.co/datasets/castorini/afriberta-corpus @ d83da9653ef2a5f823c3693a28018e3009464522
  * Parallel : FLORES-200 dev + devtest (NLLB Team, 2022)               (CC-BY-SA 4.0)
               dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz

Processing, in order:
  1. Unicode NFC on every line.
  2. Exact line de-duplication inside each split.
  3. Held-out lines that also occur in training are removed from held-out.
  4. FLORES decontamination: any training line sharing a 13-word n-gram with a
     FLORES dev/devtest sentence of the same language is dropped (sentences
     shorter than 13 words are matched whole).
  5. Byte caps per language; byte files written as raw UTF-8 (uint8).
  6. Byte-level BPE tokenizers (2k / 8k / 32k) trained on a sample drawn with
     the same English-majority mixture the models train on; token arrays
     (uint16) for the 8k tokenizer written next to the byte files.

Raw and processed files are mirrored to the private B2 bucket
`maximoai-research` under `prometheus/v2/`.  Credentials come from the
environment (B2_KEY_ID / B2_KEY / B2_S3_ENDPOINT), never from this file.

Usage:
  python scripts/build_data.py --raw <raw_dir> --out <processed_dir> [--upload]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prometheus.langs import EVAL_SEEN, EVAL_UNSEEN, FLORES_AFRICAN, FLORES_MODEL_EVAL, TRAIN_MIX  # noqa: E402
from prometheus.storage import upload_tree as upload  # noqa: E402
from prometheus.textnorm import nfc  # noqa: E402

AFRIBERTA = {"yo": "yoruba", "ha": "hausa", "ig": "igbo", "pcm": "pidgin", "sw": "swahili", "am": "amharic"}
FLORES_FOR = {"en": "eng_Latn", "yo": "yor_Latn", "ha": "hau_Latn", "ig": "ibo_Latn"}
TRAIN_CAP = {"en": 120_000_000, "yo": 60_000_000, "ha": 60_000_000, "ig": 60_000_000}
EVAL_CAP = 4_000_000
NGRAM = 13
BPE_SIZES = (2048, 8192, 32768)
MAIN_VOCAB = 8192
SPECIALS = ["<bos>", "<pad>"]
WORD = re.compile(r"\w+", re.UNICODE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def words(line: str) -> list[str]:
    return WORD.findall(line.lower())


def ngrams(ws: list[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    if len(ws) < n:
        return {tuple(ws)} if ws else set()
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def flores_sentences(raw: Path, code: str) -> list[str]:
    out = []
    for split in ("dev", "devtest"):
        p = raw / "flores200_dataset" / split / f"{code}.{split}"
        out += [nfc(s.strip()) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
    return out


def dedupe(lines: list[str]) -> list[str]:
    seen, out = set(), []
    for line in lines:
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def read_lines(path: Path) -> list[str]:
    return [nfc(l.strip()) for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]


def load_c4(raw: Path) -> tuple[list[str], list[str]]:
    """Split C4 documents 95/5 by a stable hash of the document text."""
    train, held = [], []
    with gzip.open(raw / "c4-validation.00000-of-00008.json.gz", "rt", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)["text"]
            lines = [nfc(l.strip()) for l in doc.splitlines() if l.strip()]
            bucket = int(hashlib.md5(doc.encode()).hexdigest(), 16) % 20
            (held if bucket == 0 else train).extend(lines)
    return train, held


def cap(lines: list[str], limit: int) -> list[str]:
    out, total = [], 0
    for line in lines:
        n = len(line.encode("utf-8")) + 1
        if total + n > limit:
            break
        out.append(line)
        total += n
    return out


def write_bytes(lines: list[str], path: Path) -> int:
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(data)
    return len(data)


def train_bpe(sample_text: str, vocab: int, path: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    chunks = [sample_text[i:i + 1_000_000] for i in range(0, len(sample_text), 1_000_000)]
    tok.train_from_iterator(chunks, trainer)
    tok.save(str(path))
    return tok


def token_byte_lengths(tok) -> np.ndarray:
    """Bytes covered by each token id (ByteLevel: one alphabet char = one byte)."""
    vocab = tok.get_vocab()
    lens = np.zeros(tok.get_vocab_size(), dtype=np.int16)
    for s, i in vocab.items():
        lens[i] = 0 if s in SPECIALS else len(s)
    return lens


def encode_file(tok, path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    pieces = [l + "\n" for l in lines[:-1]]
    ids: list[int] = []
    for start in range(0, len(pieces), 20_000):
        for enc in tok.encode_batch(pieces[start:start + 20_000]):
            ids.extend(enc.ids)
    arr = np.asarray(ids, dtype=np.uint16)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()
    raw, out = args.raw, args.out
    for sub in ("train", "eval", "flores", "bpe"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest: dict = {"sources": {}, "train": {}, "eval": {}, "decontamination": {}, "flores": {}, "bpe": {}}
    for p in sorted(raw.rglob("*")):
        if p.is_file() and p.suffix in {".gz", ".zip"}:
            manifest["sources"][p.name] = {"sha256": sha256(p), "bytes": p.stat().st_size}

    # ---------------- raw text ----------------
    print("== loading", flush=True)
    c4_train, c4_held = load_c4(raw)
    splits = {"train": {"en": c4_train}, "eval": {"en": c4_held}}
    ab = raw / "afriberta"
    for lang in ("yo", "ha", "ig"):
        splits["train"][lang] = read_lines(ab / f"{AFRIBERTA[lang]}_train" / "train.txt")
    for lang in EVAL_SEEN[1:] + EVAL_UNSEEN:
        splits["eval"][lang] = read_lines(ab / f"{AFRIBERTA[lang]}_eval" / "eval.txt")

    # ---------------- cleaning + decontamination ----------------
    rng = random.Random(args.seed)
    for lang, lines in splits["train"].items():
        before = len(lines)
        lines = dedupe(lines)
        fl = flores_sentences(raw, FLORES_FOR[lang])
        bad: set[tuple[str, ...]] = set()
        for s in fl:
            bad |= ngrams(words(s))
        kept, dropped = [], 0
        for line in lines:
            ws = words(line)
            grams = ngrams(ws)
            if grams & bad:
                dropped += 1
                continue
            kept.append(line)
        rng.shuffle(kept)
        kept = cap(kept, TRAIN_CAP[lang])
        splits["train"][lang] = kept
        manifest["decontamination"][lang] = {
            "lines_in": before, "duplicate_lines_removed": before - len(lines),
            "flores_13gram_overlap_lines_removed": dropped,
        }
        print(f"  train {lang}: {before} lines -> {len(kept)} (dupes {before-len(lines)}, flores-overlap {dropped})", flush=True)

    for lang, lines in splits["eval"].items():
        train_set = set(splits["train"].get(lang, []))
        before = len(lines)
        lines = [l for l in dedupe(lines) if l not in train_set]
        rng.shuffle(lines)
        lines = cap(lines, EVAL_CAP)
        splits["eval"][lang] = lines
        manifest["decontamination"][f"eval_{lang}"] = {"lines_in": before, "lines_out": len(lines)}
        print(f"  eval {lang}: {before} -> {len(lines)}", flush=True)

    for split, langs in splits.items():
        for lang, lines in langs.items():
            p = out / split / f"{lang}.bin"
            n = write_bytes(lines, p)
            manifest[split][lang] = {"bytes": n, "lines": len(lines), "sha256": sha256(p)}

    # ---------------- FLORES (parallel) ----------------
    codes = sorted(set(FLORES_AFRICAN) | set(FLORES_MODEL_EVAL.values()) | {"eng_Latn"})
    for code in codes:
        for split in ("dev", "devtest"):
            src = raw / "flores200_dataset" / split / f"{code}.{split}"
            lines = [nfc(s.rstrip("\n")) for s in src.read_text(encoding="utf-8").splitlines()]
            dst = out / "flores" / f"{code}.{split}"
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest["flores"][code] = {"devtest_sentences": len(lines)}

    # ---------------- BPE ----------------
    print("== BPE", flush=True)
    sample_parts = []
    budget = 60_000_000
    for lang, w in TRAIN_MIX.items():
        text = (out / "train" / f"{lang}.bin").read_bytes()[: int(budget * w)].decode("utf-8", "ignore")
        sample_parts.append(text)
    sample = "\n".join(sample_parts)
    toks = {}
    for v in BPE_SIZES:
        p = out / "bpe" / f"bpe_{v}.json"
        toks[v] = train_bpe(sample, v, p)
        manifest["bpe"][f"bpe_{v}"] = {"vocab": toks[v].get_vocab_size(), "sha256": sha256(p)}
        print(f"  trained bpe_{v}", flush=True)
    main_tok = toks[MAIN_VOCAB]
    np.save(out / "bpe" / f"token_bytes_{MAIN_VOCAB}.npy", token_byte_lengths(main_tok))
    for split in ("train", "eval"):
        for lang in splits[split]:
            ids = encode_file(main_tok, out / split / f"{lang}.bin")
            np.save(out / split / f"{lang}.bpe{MAIN_VOCAB}.npy", ids)
            lens = token_byte_lengths(main_tok)[ids.astype(np.int64)]
            manifest[split][lang][f"bpe{MAIN_VOCAB}_tokens"] = int(len(ids))
            manifest[split][lang][f"bpe{MAIN_VOCAB}_bytes_check"] = int(lens.sum())
            print(f"  {split}/{lang}: {len(ids)} tokens, {manifest[split][lang]['bytes']/len(ids):.2f} bytes/token", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("wrote", out / "manifest.json", flush=True)

    if args.upload:
        print("== upload to B2", flush=True)
        upload(raw, "prometheus/v2/raw", (".gz", ".zip"))
        upload(out, "prometheus/v2/processed")


if __name__ == "__main__":
    main()
