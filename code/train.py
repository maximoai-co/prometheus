"""PROMETHEUS / MOIRAI — representation study (minimal, honest, reproducible).

Three input representations are compared under a *matched budget* (same bytes
seen, same parameter scale, same optimizer):

  1. BYTE      — every raw byte is a position in the main Transformer.
                 (pure byte-level baseline; cf. ByT5 / LlamaByte)

  2. BPE       — a small BPE vocabulary learned on the training mix.
                 (conventional subword baseline; cf. Llama/GPT tokenizers)

  3. MOIRAI    — the PROMETHEUS mechanism: a learned, content-adaptive
                 downsampler ("the Fates cut the thread").  A small conv
                 encoder emits one boundary probability per byte; bytes are
                 grouped into variable-length chunks; the main Transformer runs
                 over chunk means.  Boundaries are trained end-to-end with the
                 next-byte objective + a compression-ratio penalty (as in
                 Cartesia's H-Net / dynamic chunking, reimplemented from the
                 paper's description for independent study).

What we measure
---------------
  * bytes-per-position (compression) per representation
  * validation bits-per-byte on the *training* distribution
  * ANAMNESIS transfer: at a matched number of training bytes, bits-per-byte
    on held-out distributions (other African languages + an *unseen* language,
    Igbo) — the loss-to-loss question the paper is about.
  * the LETHE GAP: how much more a language "costs" under BPE vs bytes
    (fertility), the fairness number the PROMETHEUS program is built on.

Run:  python research/prometheus/code/train.py --config research/prometheus/configs/smoke.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def read(path: Path) -> str:
    return path.read_text(errors="ignore")


def byte_tensor(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)


@dataclass
class Corpus:
    train: dict[str, np.ndarray]  # name -> uint8 ids
    evals: dict[str, np.ndarray]


def load_corpus() -> Corpus:
    train, evals = {}, {}
    for p in sorted((DATA / "train").glob("*.txt")):
        train[p.stem] = byte_tensor(read(p))
    for p in sorted((DATA / "eval").glob("*.txt")):
        evals[p.stem] = byte_tensor(read(p))
    return Corpus(train, evals)


class BPETokenizer:
    """Thin wrapper over HF `tokenizers` BPE trained on the training mix."""

    def __init__(self, corpus: Corpus, vocab_size: int, path: Path):
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        self.path = path
        if path.exists():
            self.tok = Tokenizer.from_file(str(path))
            return
        text = "\n\n".join(bytes(a.tolist()).decode("utf-8", "ignore") for a in corpus.train.values())
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<pad>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator([text], trainer)
        path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(path))
        self.tok = tok

    def encode(self, data: np.ndarray) -> np.ndarray:
        text = bytes(data.tolist()).decode("utf-8", "ignore")
        ids = self.tok.encode(text).ids
        return np.asarray(ids, dtype=np.int64)

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()


def fertility(tok: BPETokenizer, data: np.ndarray) -> float:
    """Bytes per token on a byte array (higher = better compression)."""
    text = bytes(data.tolist()).decode("utf-8", "ignore")
    ntok = len(tok.tok.encode(text).ids)
    return len(text.encode("utf-8")) / max(1, ntok)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, d, heads, ctx):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ctx = ctx

    def forward(self, x):
        h = self.ln1(x)
        T = h.size(1)
        mask = torch.triu(torch.ones(T, T, device=h.device, dtype=torch.bool), diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class MainNet(nn.Module):
    """The (expensive) Transformer that runs over *positions*, not bytes."""

    def __init__(self, d, heads, layers, ctx, in_dim):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList([Block(d, heads, ctx) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.ctx = ctx

    def forward(self, x):
        x = self.proj_in(x)[:, -self.ctx:]
        for b in self.blocks:
            x = b(x)
        return self.ln(x)


class ByteModel(nn.Module):
    """1 position per byte."""
    kind = "byte"

    def __init__(self, d=256, heads=4, layers=4, ctx=256):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.net = MainNet(d, heads, layers, ctx, d)
        self.head = nn.Linear(d, 256)
        self.ctx = ctx

    def forward(self, ids):  # ids: (B, T) uint8
        x = self.emb(ids)
        x = self.net(x)
        return self.head(x)


class BPEModel(nn.Module):
    kind = "bpe"

    def __init__(self, vocab, d=256, heads=4, layers=4, ctx=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.net = MainNet(d, heads, layers, ctx, d)
        self.head = nn.Linear(d, vocab)
        self.ctx = ctx

    def forward(self, ids):
        x = self.emb(ids)
        x = self.net(x)
        return self.head(x)


class Moirai(nn.Module):
    """PROMETHEUS mechanism: learned content-adaptive byte chunking.

    enc: small conv encoder over bytes -> per-byte feature
    route: boundary logits from adjacent-vector dissimilarity
    downsample: keep boundary positions (chunk starts); chunk mean features
    main: Transformer over chunks
    head: predict next byte inside each chunk (per-byte reconstruction)
    """
    kind = "moirai"

    def __init__(self, d=256, heads=4, layers=4, ctx=256, target_ratio=4.0, alpha=0.03,
                 dec_layers=2):
        super().__init__()
        self.ctx = ctx
        self.target_ratio = target_ratio
        self.alpha = alpha
        ed = 160
        # causal (left-padded) conv encoder so byte t never sees byte t+1
        self.enc = nn.Sequential(
            nn.Conv1d(256, ed, 5, padding=4), nn.GELU(),
            nn.Conv1d(ed, ed, 5, padding=4), nn.GELU(),
        )
        self.q_proj = nn.Linear(ed, ed)
        self.k_proj = nn.Linear(ed, ed)
        # main (expensive) network runs over CHUNKS
        self.net = MainNet(d, heads, layers, ctx, ed)
        # decoder network runs over BYTES, conditioned on the previous chunk latent
        self.byte_emb = nn.Embedding(256, d)
        self.dec_in = nn.Linear(2 * d, d)
        self.dec = nn.ModuleList([Block(d, heads, ctx) for _ in range(dec_layers)])
        self.dec_ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)

    def encode_bytes(self, ids):
        B, T = ids.shape
        onehot = F.one_hot(ids, 256).float().transpose(1, 2)  # B,256,T
        h = self.enc(onehot)[:, :, :T].transpose(1, 2)         # B,T,ed (causal)
        return h

    def forward(self, ids, return_chunks=False):
        B, T = ids.shape
        h = self.encode_bytes(ids)                       # B,T,ed  (causal)
        q = F.normalize(self.q_proj(h), dim=-1)
        k = F.normalize(self.k_proj(h), dim=-1)
        # boundary prob at t from dissimilarity to previous byte (causal: t-1 only)
        sim = (q[:, 1:] * k[:, :-1]).sum(-1)             # B,T-1
        p = 0.5 * (1.0 - sim)                             # B,T-1 in [0,1]
        p = torch.cat([torch.ones(B, 1, device=ids.device), p], dim=1)  # byte 0 starts chunk
        hard = (p >= 0.5).float()
        keep = hard + (p - p.detach())                   # STE boundary gate
        bnd = (p >= 0.5).long()
        bnd[:, 0] = 1
        chunk_id = torch.cumsum(bnd, dim=1) - 1          # B,T (chunk index per byte)
        n_chunks = int(chunk_id.max().item()) + 1
        # chunk latent = mean of causal encoder feats over the chunk's bytes
        chunk_feat = torch.zeros(B, n_chunks, h.size(-1), device=ids.device)
        cnt = torch.zeros(B, n_chunks, 1, device=ids.device)
        idx = chunk_id.unsqueeze(-1).expand(-1, -1, h.size(-1))
        chunk_feat.scatter_add_(1, idx, h * keep.unsqueeze(-1))
        cnt.scatter_add_(1, chunk_id.unsqueeze(-1), keep.unsqueeze(-1))
        chunk_feat = chunk_feat / cnt.clamp_min(1e-6)
        z = self.net(chunk_feat)                          # B, Nc, d  (causal over chunks)
        # byte t may only condition on the PREVIOUS chunk's full-history latent
        prev_chunk = (chunk_id - 1).clamp_min(0)
        z_prev = torch.gather(z, 1, prev_chunk.unsqueeze(-1).expand(-1, -1, z.size(-1)))
        # decoder network over bytes: [byte emb, prev-chunk latent] -> causal blocks
        x = self.dec_in(torch.cat([self.byte_emb(ids), z_prev], dim=-1))
        for b in self.dec:
            x = b(x)
        logits = self.head(self.dec_ln(x))               # B,T,256
        # compression-ratio penalty (dynamic-chunking L_ratio)
        kept_frac = keep.mean(dim=1)
        N = self.target_ratio
        g = p.mean(dim=1)
        l_ratio = (N / (N - 1)) * ((N - 1) * kept_frac * g + (1 - kept_frac) * (1 - g))
        aux = {"l_ratio": l_ratio.mean(), "bytes_per_pos": 1.0 / kept_frac.mean().clamp_min(1e-3)}
        if return_chunks:
            aux["chunk_id"] = chunk_id
        return logits, aux


# --------------------------------------------------------------------------- #
# Training / eval
# --------------------------------------------------------------------------- #
def batches_byte(data, B, T, steps, rng):
    n = (len(data) - T - 1) // 1
    for _ in range(steps):
        ix = rng.integers(0, max(1, n - B), size=B)
        x = np.stack([data[i:i + T] for i in ix])
        y = np.stack([data[i + 1:i + T + 1] for i in ix])
        yield torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)


def batches_tok(data, B, T, steps, rng):
    n = (len(data) - T - 1)
    for _ in range(steps):
        ix = rng.integers(0, max(1, n - B), size=B)
        x = np.stack([data[i:i + T] for i in ix])
        y = np.stack([data[i + 1:i + T + 1] for i in ix])
        yield torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)


def eval_bpb(model, kind, data, tok=None, B=8, T=256, max_batches=40):
    """Bits per BYTE on a byte array, comparable across representations.

    byte/moirai: predict every next byte directly -> sum NLL bits / #bytes.
    bpe: predict next token -> sum NLL bits over tokens, divide by the number
         of *bytes* those target tokens decode to (proper bits/byte).
    """
    model.eval()
    total_bits, total_bytes = 0.0, 0
    if kind == "bpe":
        # Work in token space; count the bytes the *target* tokens decode to.
        ctx = getattr(model, "ctx", T)
        n = max(1, len(data) - 1)
        n_win = min(max_batches, n // 512)
        starts = np.linspace(0, max(0, n - 1), num=max(1, n_win), dtype=int)
        with torch.no_grad():
            for s in starts:
                seg = data[s:s + 2048]
                ids = tok.encode(seg)
                if len(ids) < 3:
                    continue
                ids = ids[: ctx + 1]
                xb = torch.from_numpy(ids[:-1][None]).to(DEVICE)
                yb = torch.from_numpy(ids[1:][None]).to(DEVICE)
                logits = model(xb)
                nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
                total_bits += nll.item() / math.log(2)
                # bytes covered by the *scored* target tokens (ids[1:])
                covered = tok.tok.decode(ids[1:].tolist(), skip_special_tokens=False)
                total_bytes += len(covered.encode("utf-8"))
        model.train()
        return total_bits / max(1, total_bytes)

    T = min(T, getattr(model, "ctx", T), len(data) - 2)
    n = max(1, (len(data) - T - 1))
    n_win = min(max_batches * B, n)
    ix = np.linspace(0, max(0, n - 1), num=n_win, dtype=int)
    with torch.no_grad():
        for b in range(0, len(ix), B):
            starts = ix[b:b + B]
            if len(starts) == 0:
                continue
            x = np.stack([data[i:i + T] for i in starts])
            y = np.stack([data[i + 1:i + T + 1] for i in starts])
            xb = torch.from_numpy(x).to(DEVICE)
            yb = torch.from_numpy(y).to(DEVICE)
            logits = model(xb) if kind == "byte" else model(xb)[0]
            nll = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), reduction="sum")
            total_bits += nll.item() / math.log(2)
            total_bytes += yb.numel()
    model.train()
    return total_bits / max(1, total_bytes)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def train_one(kind, corpus, tok, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = cfg["d"]; heads = cfg["heads"]; layers = cfg["layers"]; ctx = cfg["ctx"]
    steps = cfg["steps"]; B = cfg["batch"]
    if kind == "byte":
        model = ByteModel(d, heads, layers, ctx)
        mixed = np.concatenate([corpus.train["en"], corpus.train["yo"], corpus.train["ha"], corpus.train["code"]])
    elif kind == "bpe":
        model = BPEModel(tok.vocab_size, d, heads, layers, ctx)
        parts = []
        for name in ["en", "yo", "ha", "code"]:
            ids = tok.encode(corpus.train[name])
            parts.append(ids)
        mixed = np.concatenate(parts)
    else:
        model = Moirai(d, heads, layers, ctx, target_ratio=cfg.get("target_ratio", 4.0))
        mixed = np.concatenate([corpus.train["en"], corpus.train["yo"], corpus.train["ha"], corpus.train["code"]])
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    T = ctx
    gen = batches_byte(mixed, B, T, steps, rng) if kind in ("byte", "moirai") else batches_tok(mixed, B, T, steps, rng)
    t0 = time.time()
    losses = []
    curve = []  # ANAMNESIS: bpb on each eval set at checkpoints
    ck_every = max(1, steps // cfg.get("eval_points", 6))
    for i, (x, y) in enumerate(gen):
        opt.zero_grad()
        if kind == "moirai":
            logits, aux = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + model.alpha * aux["l_ratio"]
        elif kind == "byte":
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if i % ck_every == 0 or i == steps - 1:
            pt = {"step": i, "bytes_seen": (i + 1) * B * T, "bpb": {}}
            for name, arr in corpus.evals.items():
                pt["bpb"][name] = round(eval_bpb(model, kind, arr, tok, max_batches=16), 4)
            curve.append(pt)
            print(f"  [{kind} s{seed}] step {i}/{steps} loss {loss.item():.3f} "
                  f"ckpt {json.dumps(pt['bpb'])} ({time.time()-t0:.0f}s)", flush=True)
        elif i % max(1, steps // 8) == 0:
            print(f"  [{kind} s{seed}] step {i}/{steps} loss {loss.item():.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return model, float(np.mean(losses[-20:])), time.time() - t0, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    ckpt = ROOT / "checkpoints"
    ckpt.mkdir(exist_ok=True)

    print("device:", DEVICE, flush=True)
    corpus = load_corpus()
    tok = BPETokenizer(corpus, cfg["vocab"], ckpt / f"bpe_{cfg['vocab']}.json")
    print("BPE vocab", tok.vocab_size, flush=True)

    # LETHE GAP: fertility per language (bytes per token) — the fairness number
    fert = {}
    for name, arr in {**corpus.train, **corpus.evals}.items():
        fert[name] = fertility(tok, arr[:400_000])
    print("fertility (bytes/token):", {k: round(v, 2) for k, v in fert.items()}, flush=True)

    results = {"config": cfg, "device": DEVICE, "fertility": fert, "runs": []}
    seeds = cfg.get("seeds", [0])
    for kind in cfg["kinds"]:
        for seed in seeds:
            print(f"=== train {kind} seed {seed} ===", flush=True)
            model, train_loss, secs, curve = train_one(kind, corpus, tok, cfg, seed)
            rec = {"kind": kind, "seed": seed, "params": count_params(model),
                   "train_loss": train_loss, "secs": round(secs, 1), "bpb": {}, "curve": curve}
            for name, arr in corpus.evals.items():
                rec["bpb"][name] = round(eval_bpb(model, kind, arr, tok), 4)
            if kind == "moirai":
                with torch.no_grad():
                    xb = torch.from_numpy(corpus.evals["en"][:512][None]).to(DEVICE)
                    _, aux = model(xb, return_chunks=True)
                    rec["bytes_per_pos"] = round(float(aux["bytes_per_pos"]), 2)
            elif kind == "byte":
                rec["bytes_per_pos"] = 1.0
            else:
                rec["bytes_per_pos"] = round(float(np.mean(list(fert.values()))), 2)
            print("  ->", json.dumps(rec["bpb"]), "bpp", rec["bytes_per_pos"], flush=True)
            torch.save(model.state_dict(), ckpt / f"{kind}_s{seed}.pt")
            results["runs"].append(rec)

    (out / f"{cfg['name']}.json").write_text(json.dumps(results, indent=2))
    print("wrote", out / f"{cfg['name']}.json", flush=True)


if __name__ == "__main__":
    main()
