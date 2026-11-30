"""Train one PROMETHEUS v2 configuration and evaluate it along the way.

    python -m prometheus.train --data <processed_dir> --size S --rep moirai --seed 0 --out run.json

Writes one JSON with the config, parameter counts, exact training FLOPs, a
loss curve with ~10 evaluation checkpoints (in-domain bits/byte for 7 languages,
FLORES bits/sentence and positions/sentence for 8 languages) and a final
evaluation that adds the orthography stress test and MOIRAI boundary analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import PAD, Corpus, TrainSampler, eval_windows, flores_sentences, make_eval_batch
from .flops import forward_flops
from .langs import EVAL_SEEN, EVAL_UNSEEN, FLORES_MODEL_EVAL, TRAIN_MIX
from .models import ModelConfig, build, count_params

WINDOW = 512
BATCH = 64
SIZES = {
    #      d   layers  d_outer  bytes seen     peak lr
    "S": (256, 4, 192, 100_000_000, 2.0e-3),
    "M": (384, 6, 256, 200_000_000, 1.5e-3),
    "L": (512, 8, 384, 400_000_000, 1.0e-3),
    "T": (64, 2, 64, 400_000, 2.0e-3),   # smoke test only
}
ORTHO_LANGS = {"yo": ("nfc", "nfd", "notone", "ascii"),
               "ig": ("nfc", "nfd", "notone", "ascii"),
               "ha": ("nfc", "nfd", "ascii")}


def model_config(size: str, rep: str, variant: str = "", vocab: int = 8192) -> ModelConfig:
    d, L, do, _, _ = SIZES[size]
    assert variant in ("", "local", "utf8"), variant
    scope = "local" if variant == "local" else "global"
    return ModelConfig(rep=rep, d=d, n_layer=L, vocab=vocab, d_outer=do, ratio_scope=scope,
                       char_aware=variant == "utf8")


@torch.no_grad()
def score(model, cfg, corpus, texts: list[bytes], device: str, max_tokens: int = 65536):
    """Per-text bits, main-network positions and forward FLOPs."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    bits = [0.0] * len(texts)
    pos = [0.0] * len(texts)
    flops = [0.0] * len(texts)
    i = 0
    while i < len(order):
        j, longest = i, 0
        while j < len(order) and max(longest, len(texts[order[j]])) * (j - i + 1) <= max_tokens:
            longest = max(longest, len(texts[order[j]]))
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        batch = make_eval_batch([texts[k] for k in idx], cfg.rep, corpus, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, aux = model(batch.x, batch.valid) if cfg.rep == "moirai" else model(batch.x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), batch.y.reshape(-1),
                              ignore_index=PAD, reduction="none").view(batch.y.shape)
        per = (nll.sum(1) / math.log(2)).tolist()
        n_in = batch.valid.sum(1).tolist()
        if cfg.rep == "moirai":
            last = (batch.valid.sum(1) - 1).clamp_min(0)
            n_ch = (aux["chunk_id"].gather(1, last.unsqueeze(1)).squeeze(1) + 1).tolist()
        for r, k in enumerate(idx):
            bits[k] = per[r]
            if cfg.rep == "moirai":
                pos[k] = float(n_ch[r])
                flops[k] = forward_flops(cfg, n_in[r], n_ch[r])
            else:
                pos[k] = float(n_in[r])
                flops[k] = forward_flops(cfg, n_in[r])
        i = j
    model.train()
    return bits, pos, flops


def summarize(bits, pos, flops, texts):
    nb = sum(len(t) for t in texts)
    return {"bpb": sum(bits) / nb, "bits_per_text": float(np.mean(bits)),
            "pos_per_text": float(np.mean(pos)), "fwd_flops_per_text": float(np.mean(flops)),
            "bytes_per_text": nb / len(texts), "bytes_per_pos": nb / max(1e-9, sum(pos)), "n": len(texts)}


def _boundary_rows(model, corpus, texts, device, batch_size: int = 128):
    """Yield (row, text, boundary matrix of its batch) in batches, so the analysis
    can run over all FLORES sentences without one giant batch."""
    for i0 in range(0, len(texts), batch_size):
        sub = texts[i0:i0 + batch_size]
        batch = make_eval_batch(sub, "moirai", corpus, device)
        _, aux = model(batch.x, batch.valid)
        b = aux["boundaries"].cpu().numpy()
        for r, t in enumerate(sub):
            yield r, t, b


@torch.no_grad()
def boundary_analysis(model, corpus, texts_by_lang: dict[str, list[bytes]], device: str):
    """Where does MOIRAI cut? Per language:
      cuts_at_word_boundary  share of chunks whose first byte is whitespace or
                             follows whitespace (both are word edges; GPT-style
                             tokens start with the space, " world")
      cuts_inside_utf8_char  share of chunks that start on a UTF-8 continuation
                             byte, i.e. split a character in two
      combining_marks_starting_chunk  share of combining marks (tone marks,
                             under-dots in NFD) that start a chunk
    plus a few segmented examples. A chunk "starts" at input position p, which
    holds byte t[p-1] (position 0 is BOS)."""
    out = {}
    for lang, texts in texts_by_lang.items():
        word_edge = mid_char = cut_total = 0
        mark_bytes = mark_cuts = 0
        examples = []
        for r, t, b in _boundary_rows(model, corpus, texts, device):
            cuts = [p for p in range(1, len(t)) if b[r, p]]
            cut_total += len(cuts)
            ws = b" \n\t"
            word_edge += sum(1 for p in cuts if p == 1 or t[p - 1] in ws or t[p - 2] in ws)
            mid_char += sum(1 for p in cuts if 0x80 <= t[p - 1] < 0xC0)
            s = t.decode("utf-8")
            offs, o = [], 0
            for ch in s:
                n = len(ch.encode("utf-8"))
                if unicodedata.combining(ch):
                    mark_bytes += 1
                    mark_cuts += int(b[r, o + 1]) if o + 1 < b.shape[1] else 0
                offs.append(o)
                o += n
            if len(examples) < 4:
                pieces, last = [], 0
                for p in cuts:
                    pieces.append(t[last:p - 1].decode("utf-8", "replace"))
                    last = p - 1
                pieces.append(t[last:].decode("utf-8", "replace"))
                examples.append([x for x in pieces if x])
        out[lang] = {"cuts_at_word_boundary": word_edge / max(1, cut_total),
                     "cuts_inside_utf8_char": mid_char / max(1, cut_total),
                     "bytes_per_chunk": sum(len(t) for t in texts) / max(1, cut_total + len(texts)),
                     "combining_marks_starting_chunk": mark_cuts / max(1, mark_bytes),
                     "combining_mark_chars": mark_bytes, "examples": examples}
    return out


def evaluate(model, cfg, corpus, sets, device, final: bool):
    res = {"indomain": {}, "flores": {}}
    for lang, texts in sets["indomain"].items():
        res["indomain"][lang] = summarize(*score(model, cfg, corpus, texts, device), texts)
    for lang, texts in sets["flores"].items():
        res["flores"][lang] = summarize(*score(model, cfg, corpus, texts, device), texts)
    if final:
        res["orthography"] = {}
        for (lang, var), texts in sets["ortho"].items():
            res["orthography"].setdefault(lang, {})[var] = summarize(*score(model, cfg, corpus, texts, device), texts)
        if cfg.rep == "moirai":
            res["boundaries"] = boundary_analysis(model, corpus, sets["examples"], device)
    return res


def eval_sets(corpus, small: bool = False):
    """Checkpoint sets (smaller) and final sets (full), identical for every model.
    In-domain: fixed held-out windows (seed 0 for checkpoints, seed 1 for the final
    evaluation, so the final numbers are on text never used to watch training).
    FLORES: devtest sentence ids kept only where all 8 languages fit the window."""
    sets = {"indomain": {l: eval_windows(corpus, l, 32 if small else 96, WINDOW) for l in EVAL_SEEN + EVAL_UNSEEN}}
    flores, keep = flores_sentences(corpus, FLORES_MODEL_EVAL, WINDOW - 2)
    sets["flores"] = {l: flores[(l, "nfc")][: (64 if small else 300)] for l in FLORES_MODEL_EVAL}
    final_sets = {
        "indomain": {l: eval_windows(corpus, l, 64 if small else 512, WINDOW, seed=1) for l in EVAL_SEEN + EVAL_UNSEEN},
        "flores": {l: flores[(l, "nfc")] for l in FLORES_MODEL_EVAL},
    }
    ortho_codes = {l: FLORES_MODEL_EVAL[l] for l in ORTHO_LANGS}
    ortho, _ = flores_sentences(corpus, ortho_codes, WINDOW - 2, ORTHO_LANGS)
    final_sets["ortho"] = {k: v[: (64 if small else 10_000)] for k, v in ortho.items()}
    final_sets["examples"] = {l: flores[(l, "nfc")][:6] for l in FLORES_MODEL_EVAL}
    return sets, final_sets, keep


def lr_at(step: int, total: int, peak: float, warmup: int = 200) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def run(data: Path, size: str, rep: str, seed: int, variant: str = "", out: Path | None = None,
        device: str | None = None, ckpt: Path | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    corpus = Corpus(data)
    cfg = model_config(size, rep, variant, corpus.vocab)
    model = build(cfg).to(device)
    _, _, _, budget, peak = SIZES[size]
    steps = max(20, budget // (BATCH * WINDOW))
    sets, final_sets, keep = eval_sets(corpus, small=size == "T")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and "router" not in n else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=peak, betas=(0.9, 0.95), eps=1e-8,
                            fused=device == "cuda")
    sampler = TrainSampler(corpus, rep, TRAIN_MIX, BATCH, WINDOW, seed, device)
    ck = sorted({max(1, int(round(steps * f))) for f in np.geomspace(0.02, 1.0, 10)})
    record = {"size": size, "rep": rep, "variant": variant, "seed": seed, "config": cfg.__dict__,
              "steps": steps, "batch": BATCH, "window": WINDOW, "peak_lr": peak, "device": device,
              "params": count_params(model), "params_non_embedding": count_params(model, True),
              "flores_kept_ids": len(keep), "curve": []}
    bytes_seen = 0
    train_flops = 0.0
    ratio_hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        batch = next(sampler)
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, steps, peak)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, aux = model(batch.x, batch.valid) if rep == "moirai" else model(batch.x)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), batch.y.reshape(-1), ignore_index=PAD)
            loss = ce + (cfg.alpha * aux["l_ratio"] if rep == "moirai" else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bytes_seen += batch.n_bytes
        n_pos = batch.valid.sum(1).tolist()
        if rep == "moirai":
            n_ch = aux["n_chunks"].tolist()
            train_flops += 3 * sum(forward_flops(cfg, a, c) for a, c in zip(n_pos, n_ch))
            ratio_hist.append(float(aux["boundary_frac"]))
        else:
            train_flops += 3 * sum(forward_flops(cfg, a) for a in n_pos)
        if step in ck:
            final = step == steps
            ev = evaluate(model, cfg, corpus, final_sets if final else sets, device, final)
            bits_per_pos = ce.item() / math.log(2)
            point = {"step": step, "bytes_seen": bytes_seen, "train_flops": train_flops,
                     "train_loss_bits_per_pos": bits_per_pos, "elapsed_s": round(time.time() - t0, 1), **ev}
            if rep == "moirai":
                point["train_bytes_per_chunk"] = 1.0 / max(1e-6, float(np.mean(ratio_hist[-50:])))
            record["curve"].append(point)
            msg = " ".join(f"{l}:{v['bpb']:.3f}" for l, v in ev["indomain"].items())
            print(f"[{size}/{rep}{('-' + variant) if variant else ''}/s{seed}] step {step}/{steps} "
                  f"{bytes_seen/1e6:.0f}MB {train_flops:.2e}F | {msg} | {time.time()-t0:.0f}s", flush=True)
    record["final"] = record["curve"][-1]
    record["wall_s"] = round(time.time() - t0, 1)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, ensure_ascii=False))
    if ckpt:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, ckpt)
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--size", default="T")
    ap.add_argument("--rep", default="byte")
    ap.add_argument("--variant", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--device")
    a = ap.parse_args()
    run(a.data, a.size, a.rep, a.seed, a.variant, a.out, a.device, a.ckpt)


if __name__ == "__main__":
    main()
