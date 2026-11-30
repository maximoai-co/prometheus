"""Analytic forward FLOPs (multiply-add = 2 FLOPs). Training = 3 x forward.

Counted: every matmul in attention projections and MLPs, attention scores and
mixing (causal, so half of n^2), output heads, MOIRAI's router projections,
down/up projections and the EMA smoothing matrix. Not counted: norms,
activations, softmax, embedding lookups (all lower order).
"""
from __future__ import annotations


def block(n: float, d: int) -> float:
    return 24.0 * n * d * d + 2.0 * n * n * d


def forward_flops(cfg, n_pos: float, n_chunks: float = 0.0) -> float:
    """Forward FLOPs for one sequence of n_pos input positions (bytes or tokens)."""
    if cfg.rep == "byte":
        return cfg.n_layer * block(n_pos, cfg.d) + 2.0 * n_pos * cfg.d * 256
    if cfg.rep == "bpe":
        return cfg.n_layer * block(n_pos, cfg.d) + 2.0 * n_pos * cfg.d * cfg.vocab
    do, d = cfg.d_outer, cfg.d
    outer = (cfg.n_enc + cfg.n_dec) * block(n_pos, do)
    router = 2.0 * 2.0 * n_pos * do * do
    main = cfg.n_layer * block(n_chunks, d) + 2.0 * 2.0 * n_chunks * do * d
    ema = 2.0 * n_chunks * n_chunks * do
    head = 2.0 * n_pos * do * 256
    return outer + router + main + ema + head
