"""Models for PROMETHEUS v2.

Three ways to feed text to the same Transformer core:

  ByteLM   one position per UTF-8 byte                       (ByT5 / MambaByte line)
  BPELM    one position per byte-level BPE token             (GPT / Llama line)
  Moirai   learned dynamic chunking: a byte encoder, a router that cuts the byte
           stream into variable-length chunks, the main network over chunks, and a
           byte decoder (one-stage H-Net design, Hwang, Wang & Gu, 2025).

Every model is strictly causal: logits at position t depend on inputs x[0..t]
only. tests/test_causality.py checks this by perturbing future inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_BYTE = 256  # extra input id for byte models; outputs stay 256-way


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 4096, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: B,H,T,D
        T = x.size(2)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, d: int, n_head: int, rotary: Rotary):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.rotary = rotary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)
        q, k = self.rotary(q), self.rotary(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class Stack(nn.Module):
    def __init__(self, d: int, n_layer: int, max_len: int = 4096):
        super().__init__()
        n_head = max(1, d // 64)
        self.rotary = Rotary(d // n_head, max_len)
        self.blocks = nn.ModuleList([Block(d, n_head, self.rotary) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return self.ln(x)


def _init(module: nn.Module, n_layer_total: int) -> None:
    for name, p in module.named_parameters():
        if p.dim() == 2 and "router" not in name:
            nn.init.normal_(p, std=0.02)
            if name.endswith("proj.weight") or name.endswith("out.weight"):
                p.data.mul_(1 / math.sqrt(2 * max(1, n_layer_total)))


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    rep: str               # byte | bpe | moirai
    d: int                 # main network width
    n_layer: int           # main network depth
    vocab: int = 256       # bpe vocabulary (bpe only)
    d_outer: int = 0       # moirai encoder/decoder width
    n_enc: int = 2
    n_dec: int = 2
    target_ratio: float = 4.0  # moirai: target bytes per chunk (N)
    alpha: float = 0.03        # moirai: ratio-loss weight
    ratio_scope: str = "global"  # moirai: "global" (batch-level) or "local" (per sequence)
    char_aware: bool = False     # moirai-U: no chunk may start inside a UTF-8 character or on a combining mark


# --------------------------------------------------------------------------- #
# Byte and BPE models
# --------------------------------------------------------------------------- #
class ByteLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(257, cfg.d)
        self.core = Stack(cfg.d, cfg.n_layer)
        self.head = nn.Linear(cfg.d, 256, bias=False)
        _init(self, cfg.n_layer)

    def forward(self, x: torch.Tensor):
        return self.head(self.core(self.emb(x))), {}


class BPELM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.core = Stack(cfg.d, cfg.n_layer)
        _init(self, cfg.n_layer)

    def forward(self, x: torch.Tensor):
        h = self.core(self.emb(x))
        return F.linear(h, self.emb.weight), {}  # tied input/output embeddings


# --------------------------------------------------------------------------- #
# MOIRAI — learned dynamic chunking
# --------------------------------------------------------------------------- #
class Moirai(nn.Module):
    """One-stage dynamic chunking.

    encoder (bytes) -> router -> keep chunk-start states -> main (chunks)
    -> EMA smoothing over chunks -> upsample to bytes (+ encoder residual)
    -> decoder (bytes) -> 256-way next-byte logits.

    Causality: the encoder and decoder are causal; the boundary at t uses encoder
    states t and t-1 (inputs <= t); a chunk is represented by the encoder state at
    its first byte; the main network and the EMA are causal over chunks; byte t
    reads the smoothed state of the chunk that contains t, whose start is <= t.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        do, d = cfg.d_outer, cfg.d
        self.emb = nn.Embedding(257, do)
        self.encoder = Stack(do, cfg.n_enc)
        self.router_q = nn.Linear(do, do, bias=False)
        self.router_k = nn.Linear(do, do, bias=False)
        self.down = nn.Linear(do, d, bias=False)
        self.main = Stack(d, cfg.n_layer)
        self.up = nn.Linear(d, do, bias=False)
        self.decoder = Stack(do, cfg.n_dec)
        self.head = nn.Linear(do, 256, bias=False)
        _init(self, cfg.n_layer + cfg.n_enc + cfg.n_dec)
        with torch.no_grad():  # H-Net: router projections start at identity
            self.router_q.weight.copy_(torch.eye(do))
            self.router_k.weight.copy_(torch.eye(do))

    def boundaries(self, h: torch.Tensor):
        q = F.normalize(self.router_q(h), dim=-1)
        k = F.normalize(self.router_k(h), dim=-1)
        cos = (q[:, 1:] * k[:, :-1]).sum(-1)
        p = (0.5 * (1.0 - cos)).clamp(0.0, 1.0)
        p = torch.cat([torch.ones_like(p[:, :1]), p], dim=1)  # position 0 (BOS) always starts a chunk
        b = p >= 0.5
        b[:, 0] = True
        return p, b

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None):
        B, T = x.shape
        h = self.encoder(self.emb(x))                              # B,T,do
        p, b = self.boundaries(h.float())
        if self.cfg.char_aware:
            # MOIRAI-U: a chunk may not start on a UTF-8 continuation byte (0x80-0xBF),
            # which would split a character, nor on the lead byte of a combining
            # diacritic (0xCC, 0xCD: U+0300-U+037F), which would split a tone mark
            # from its vowel. Uses only the current byte, so it stays causal.
            banned = ((x >= 0x80) & (x < 0xC0)) | (x == 0xCC) | (x == 0xCD)
            p = p.masked_fill(banned, 0.0)
            b = b & ~banned
        chunk_id = torch.cumsum(b.long(), dim=1) - 1                # B,T
        n_chunks = chunk_id[:, -1] + 1                              # B
        Nc = int(n_chunks.max().item())
        # positions of chunk starts, packed left; slot T collects non-boundaries
        pos = torch.arange(T, device=x.device).expand(B, T)
        slot = torch.where(b, chunk_id, torch.full_like(chunk_id, T))
        starts = torch.zeros(B, T + 1, dtype=torch.long, device=x.device)
        starts.scatter_(1, slot, pos)
        starts = starts[:, :Nc]                                     # B,Nc
        hc = torch.gather(h, 1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        z = self.up(self.main(self.down(hc)))                       # B,Nc,do
        # EMA smoothing over chunks: zs_c = P_c z_c + (1-P_c) zs_{c-1}, as a causal matrix
        P = torch.gather(p, 1, starts).clamp(1e-4, 1.0)             # B,Nc
        logq = torch.log1p(-P.clamp(max=1 - 1e-4))
        A = torch.cumsum(logq, dim=1)
        diff = A.unsqueeze(2) - A.unsqueeze(1)                      # B,Nc(c),Nc(j)
        causal = torch.ones(Nc, Nc, dtype=torch.bool, device=x.device).tril()
        W = torch.where(causal, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff)) * P.unsqueeze(1)
        zs = torch.bmm(W, z.float()).to(z.dtype)
        # upsample: every byte reads its own chunk; confidence STE carries router gradients
        u = torch.gather(zs, 1, chunk_id.unsqueeze(-1).expand(-1, -1, zs.size(-1)))
        conf = torch.where(b, p, 1.0 - p)
        ste = (conf + (1.0 - conf).detach()).unsqueeze(-1).to(u.dtype)
        logits = self.head(self.decoder(h + u * ste))
        # ratio loss (dynamic chunking objective), BOS excluded
        if valid is None:
            valid = torch.ones(B, T, dtype=torch.bool, device=x.device)
        m = valid.clone()
        m[:, 0] = False
        mf = m.float()
        bf, pf = b.float(), p
        N = self.cfg.target_ratio
        if self.cfg.ratio_scope == "local":
            cnt = mf.sum(1).clamp_min(1)
            Fr, G = (bf * mf).sum(1) / cnt, (pf * mf).sum(1) / cnt
            l_ratio = (N / (N - 1) * ((N - 1) * Fr * G + (1 - Fr) * (1 - G))).mean()
            frac = ((bf * mf).sum() / mf.sum().clamp_min(1))
        else:
            cnt = mf.sum().clamp_min(1)
            Fr, G = (bf * mf).sum() / cnt, (pf * mf).sum() / cnt
            l_ratio = N / (N - 1) * ((N - 1) * Fr * G + (1 - Fr) * (1 - G))
            frac = Fr
        aux = {"l_ratio": l_ratio, "boundary_frac": frac.detach(), "chunk_id": chunk_id,
               "boundaries": b, "n_chunks": n_chunks}
        return logits, aux


def build(cfg: ModelConfig) -> nn.Module:
    return {"byte": ByteLM, "bpe": BPELM, "moirai": Moirai}[cfg.rep](cfg)


def count_params(model: nn.Module, non_embedding: bool = False) -> int:
    n = sum(p.numel() for p in model.parameters())
    if non_embedding:
        n -= model.emb.weight.numel()
    return n
