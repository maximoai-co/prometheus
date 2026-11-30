"""No model may see the future.

For each representation we take a random input, change every input from
position t+1 onward, and require the logits at positions 0..t to be unchanged.
This is the check that would have caught any leak through MOIRAI's chunk
boundaries, chunk pooling or EMA smoothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prometheus.models import ModelConfig, build  # noqa: E402


def _check(rep: str, vocab: int = 300, scope: str = "global", char_aware: bool = False) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(rep=rep, d=64, n_layer=2, vocab=vocab, d_outer=64, ratio_scope=scope, char_aware=char_aware)
    model = build(cfg).eval()
    if rep == "moirai":  # random router so that boundaries actually vary with content
        torch.nn.init.normal_(model.router_q.weight, std=0.5)
        torch.nn.init.normal_(model.router_k.weight, std=0.5)
    hi = vocab if rep == "bpe" else 256
    T = 96
    for trial in range(20):
        x = torch.randint(0, hi, (2, T))
        x[:, 0] = 0 if rep == "bpe" else 256
        t = int(torch.randint(4, T - 2, (1,)))
        x2 = x.clone()
        x2[:, t + 1:] = torch.randint(0, hi, (2, T - t - 1))
        with torch.no_grad():
            a = model(x)[0][:, : t + 1]
            b = model(x2)[0][:, : t + 1]
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, f"{rep}: future inputs changed logits at <= {t} (max diff {diff})"
    if rep == "moirai":
        with torch.no_grad():
            _, aux = model(x)
        frac = aux["boundaries"].float().mean().item()
        assert 0.02 < frac < 0.98, f"router degenerate in test (boundary fraction {frac})"


def test_byte_is_causal():
    _check("byte")


def test_bpe_is_causal():
    _check("bpe")


def test_moirai_global_is_causal():
    _check("moirai")


def test_moirai_local_is_causal():
    _check("moirai", scope="local")


def test_moirai_utf8_is_causal():
    _check("moirai", char_aware=True)


def test_moirai_utf8_never_splits_a_character():
    """MOIRAI-U never starts a chunk on a continuation byte or a combining-mark lead byte."""
    torch.manual_seed(0)
    cfg = ModelConfig(rep="moirai", d=64, n_layer=2, d_outer=64, char_aware=True)
    model = build(cfg).eval()
    torch.nn.init.normal_(model.router_q.weight, std=0.5)
    torch.nn.init.normal_(model.router_k.weight, std=0.5)
    text = "Ọjọ́ Ajé, Sara Danius kéde pé ẹ̀bùn náà ti dé. ሰላም ለዓለም".encode("utf-8")
    x = torch.tensor([[256] + list(text[:-1])] * 2)
    with torch.no_grad():
        _, aux = model(x)
    b = aux["boundaries"][0]
    banned = ((x[0] >= 0x80) & (x[0] < 0xC0)) | (x[0] == 0xCC) | (x[0] == 0xCD)
    assert not bool((b & banned).any()), "a chunk started inside a character or on a combining mark"
    assert int(b.sum()) > 1, "router degenerate in test"


if __name__ == "__main__":
    for f in (test_byte_is_causal, test_bpe_is_causal, test_moirai_global_is_causal, test_moirai_local_is_causal,
              test_moirai_utf8_is_causal, test_moirai_utf8_never_splits_a_character):
        f()
        print("PASS", f.__name__)
