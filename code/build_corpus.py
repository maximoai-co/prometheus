"""PROMETHEUS corpus builder.

Assembles small, fully-open corpora for the representation/transfer experiments:

  train/en.txt     English  (Wikipedia + project source code, 60/40)
  train/code.txt   Code     (project source + docs)
  train/yo.txt     Yoruba   (Wikipedia)
  train/ha.txt     Hausa    (Wikipedia)
  train/ig.txt     Igbo     (Wikipedia)
  eval/<lang>.txt  held-out slices (disjoint from train)

Everything is public (Wikipedia CC-BY-SA; our own repo).  We cap sizes so the
whole thing trains on an Apple M-series laptop in minutes, not hours.

Usage:  python research/prometheus/code/build_corpus.py --target-mb 3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UA = {"User-Agent": "MaximoAI-PROMETHEUS-research/1.0 (research; contact dev@maximoai.co)"}
HF = "https://datasets-server.huggingface.co"
WIKI = "wikimedia/wikipedia"
CONFIG = "20231101"
LANGS = {"en": "en", "yo": "yo", "ha": "ha", "ig": "ig"}


def _get(url: str, retries: int = 4) -> str:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))
    raise RuntimeError("unreachable")


def fetch_wikipedia(lang: str, target_chars: int, offset: int = 0) -> str:
    """Pull article text from the public Wikipedia dump via the HF datasets server."""
    cfg = f"{CONFIG}.{LANGS[lang]}"
    chunks: list[str] = []
    total = 0
    step = 100
    while total < target_chars:
        url = (
            f"{HF}/rows?dataset={urllib.parse.quote(WIKI)}&config={cfg}"
            f"&split=train&offset={offset}&length={step}"
        )
        try:
            rows = json.loads(_get(url))["rows"]
        except Exception:
            break
        if not rows:
            break
        for r in rows:
            t = (r["row"].get("text") or "").strip()
            if len(t) < 200:
                continue
            chunks.append(t)
            total += len(t)
        offset += step
        print(f"  [{lang}] +{step} rows -> {total/1e6:.2f}M chars", flush=True)
        if total >= target_chars:
            break
    return "\n\n".join(chunks)


def repo_code() -> str:
    """Harvest open source from this repo as the code domain."""
    exts = {".py", ".js", ".ts", ".tsx", ".jsx", ".sh", ".json", ".md", ".sql", ".css", ".html"}
    root = ROOT.parent.parent  # repo root
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", ".venv", "node_modules", "models-cache", ".bin", "__pycache__", "research"}]
        for fn in filenames:
            if Path(fn).suffix in exts:
                p = Path(dirpath) / fn
                try:
                    if p.stat().st_size > 400_000:
                        continue
                    out.append(p.read_text(errors="ignore"))
                except Exception:
                    pass
    return "\n\n".join(out)


def clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def split_train_eval(text: str, eval_frac: float = 0.12, seed: int = 0) -> tuple[str, str]:
    rng = random.Random(seed)
    paras = [p for p in text.split("\n\n") if p.strip()]
    rng.shuffle(paras)
    n_eval = max(1, int(len(paras) * eval_frac))
    return "\n\n".join(paras[n_eval:]), "\n\n".join(paras[:n_eval])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=3.0, help="target train chars per language, in MB")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    target = int(args.target_mb * 1_000_000)

    (DATA / "train").mkdir(parents=True, exist_ok=True)
    (DATA / "eval").mkdir(parents=True, exist_ok=True)

    print("== code (repo) ==", flush=True)
    code = clean(repo_code())
    print(f"  repo code chars: {len(code)/1e6:.2f}M", flush=True)

    # English = wikipedia + code (60/40) so the model sees both prose and code.
    print("== wikipedia en ==", flush=True)
    wiki_en = clean(fetch_wikipedia("en", int(target * 0.8)))
    en = clean(wiki_en[: int(target * 0.6)] + "\n\n" + code[: int(target * 0.4)])

    domains = {"en": en, "code": code[:target]}
    for lang in ["yo", "ha", "ig"]:
        print(f"== wikipedia {lang} ==", flush=True)
        domains[lang] = clean(fetch_wikipedia(lang, target))

    manifest = {}
    for name, text in domains.items():
        if not text:
            print(f"  !! {name} empty, skipping", flush=True)
            continue
        tr, ev = split_train_eval(text, seed=args.seed)
        (DATA / "train" / f"{name}.txt").write_text(tr)
        (DATA / "eval" / f"{name}.txt").write_text(ev)
        manifest[name] = {"train_chars": len(tr), "eval_chars": len(ev)}
        print(f"  {name:5s} train={len(tr)/1e6:.2f}M eval={len(ev)/1e6:.2f}M", flush=True)

    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", DATA / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
