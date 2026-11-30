"""Byte-matched data pipeline.

The single rule: every representation sees the *same bytes*. A training row is a
window of up to W bytes; byte models get those W bytes, the BPE model gets the
tokens that lie wholly inside the same W-byte span. Bytes seen, context length in
bytes and evaluation text are therefore identical across representations, and
every loss is reported in bits per byte or bits per sentence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .models import BOS_BYTE
from .textnorm import variant

PAD = -100


@dataclass
class Batch:
    x: torch.Tensor        # B,T inputs (BOS first)
    y: torch.Tensor        # B,T targets (PAD where empty)
    valid: torch.Tensor    # B,T bool, True on real positions
    n_bytes: int           # bytes covered by the scored targets


class Corpus:
    def __init__(self, root: Path, vocab: int = 8192):
        self.root = Path(root)
        self.vocab = vocab
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.tok_bytes = np.load(self.root / "bpe" / f"token_bytes_{vocab}.npy").astype(np.int64)
        self._bytes: dict[tuple[str, str], np.ndarray] = {}
        self._toks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_file(str(self.root / "bpe" / f"bpe_{self.vocab}.json"))
        return self._tokenizer

    @property
    def bos_id(self) -> int:
        return self.tokenizer.token_to_id("<bos>")

    def bytes_of(self, split: str, lang: str) -> np.ndarray:
        key = (split, lang)
        if key not in self._bytes:
            self._bytes[key] = np.fromfile(self.root / split / f"{lang}.bin", dtype=np.uint8)
        return self._bytes[key]

    def tokens_of(self, split: str, lang: str):
        key = (split, lang)
        if key not in self._toks:
            ids = np.load(self.root / split / f"{lang}.bpe{self.vocab}.npy").astype(np.int64)
            lens = self.tok_bytes[ids]
            ends = np.cumsum(lens)
            starts = ends - lens
            self._toks[key] = (ids, starts, ends)
        return self._toks[key]


class TrainSampler:
    """Infinite stream of byte-matched training batches."""

    def __init__(self, corpus: Corpus, rep: str, mix: dict[str, float], batch: int,
                 window: int, seed: int, device: str):
        self.c, self.rep, self.batch, self.W, self.device = corpus, rep, batch, window, device
        self.langs = list(mix)
        w = np.array([mix[l] for l in self.langs], dtype=np.float64)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        return self

    def __next__(self) -> Batch:
        langs = self.rng.choice(len(self.langs), size=self.batch, p=self.p)
        if self.rep == "bpe":
            return self._bpe(langs)
        return self._bytes(langs)

    def _bytes(self, langs) -> Batch:
        W = self.W
        xs = np.empty((self.batch, W), dtype=np.int64)
        ys = np.empty((self.batch, W), dtype=np.int64)
        for i, li in enumerate(langs):
            data = self.c.bytes_of("train", self.langs[li])
            s = int(self.rng.integers(0, len(data) - W))
            seg = data[s:s + W].astype(np.int64)
            xs[i, 0] = BOS_BYTE
            xs[i, 1:] = seg[:-1]
            ys[i] = seg
        x = torch.from_numpy(xs).to(self.device)
        y = torch.from_numpy(ys).to(self.device)
        return Batch(x, y, torch.ones_like(y, dtype=torch.bool), self.batch * W)

    def _bpe(self, langs) -> Batch:
        rows, n_bytes = [], 0
        for li in langs:
            ids, starts, ends = self.c.tokens_of("train", self.langs[li])
            s = int(self.rng.integers(0, int(ends[-1]) - self.W))
            a = int(np.searchsorted(starts, s, side="left"))
            b = int(np.searchsorted(ends, starts[a] + self.W, side="right"))
            rows.append(ids[a:b])
            n_bytes += int(ends[b - 1] - starts[a])
        T = max(len(r) for r in rows)
        xs = np.full((self.batch, T), self.c.bos_id, dtype=np.int64)
        ys = np.full((self.batch, T), PAD, dtype=np.int64)
        for i, r in enumerate(rows):
            xs[i, 0] = self.c.bos_id
            xs[i, 1:len(r)] = r[:-1]
            ys[i, :len(r)] = r
        x = torch.from_numpy(xs).to(self.device)
        y = torch.from_numpy(ys).to(self.device)
        return Batch(x, y, y != PAD, n_bytes)


# --------------------------------------------------------------------------- #
# Evaluation text
# --------------------------------------------------------------------------- #
def eval_windows(corpus: Corpus, lang: str, n: int, window: int, seed: int = 0) -> list[bytes]:
    """n fixed windows of held-out text, each starting at a line start and ending
    at a whitespace boundary, at most `window` bytes. Identical for every model."""
    data = corpus.bytes_of("eval", lang)
    rng = np.random.default_rng(seed)
    line_starts = np.flatnonzero(data[:-window - 1] == 10) + 1
    picks = np.sort(rng.choice(line_starts, size=min(n, len(line_starts)), replace=False))
    out = []
    for s in picks:
        seg = bytes(data[s:s + window])
        cut = max(seg.rfind(b" "), seg.rfind(b"\n"))
        seg = seg[:cut] if cut > window // 2 else seg
        seg = seg.decode("utf-8", "ignore").encode("utf-8")  # never split a character
        out.append(seg)
    return out


def flores_sentences(corpus: Corpus, codes: dict[str, str], max_bytes: int,
                     variants: dict[str, tuple[str, ...]] | None = None) -> tuple[dict, list[int]]:
    """Parallel FLORES devtest sentences. Keeps the sentence ids whose every
    language/variant fits in max_bytes, so all languages are scored on identical
    meaning. Returns {(lang, variant): [bytes]} and the kept ids."""
    variants = variants or {}
    texts = {}
    for lang, code in codes.items():
        lines = (corpus.root / "flores" / f"{code}.devtest").read_text(encoding="utf-8").split("\n")[:-1]
        for v in ("nfc",) + tuple(x for x in variants.get(lang, ()) if x != "nfc"):
            texts[(lang, v)] = [variant(s, v).encode("utf-8") for s in lines]
    n = len(next(iter(texts.values())))
    keep = [i for i in range(n) if all(len(t[i]) <= max_bytes for t in texts.values())]
    return {k: [t[i] for i in keep] for k, t in texts.items()}, keep


def make_eval_batch(texts: list[bytes], rep: str, corpus: Corpus, device: str) -> Batch:
    """Score every byte of every text from a BOS start, identically for all reps."""
    if rep == "bpe":
        seqs = [corpus.tokenizer.encode(t.decode("utf-8")).ids for t in texts]
        bos = corpus.bos_id
    else:
        seqs = [list(t) for t in texts]
        bos = BOS_BYTE
    T = max(len(s) for s in seqs)
    xs = np.full((len(seqs), T), bos if rep == "bpe" else 32, dtype=np.int64)
    ys = np.full((len(seqs), T), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        xs[i, 0] = bos
        xs[i, 1:len(s)] = s[:-1]
        ys[i, :len(s)] = s
    x = torch.from_numpy(xs).to(device)
    y = torch.from_numpy(ys).to(device)
    return Batch(x, y, y != PAD, sum(len(t) for t in texts))
