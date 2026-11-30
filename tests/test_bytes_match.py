"""Every representation is scored on exactly the same bytes.

Bits per byte only compares fairly if the BPE token stream covers each text's
bytes exactly: no prefix space, no dropped bytes, no added specials. This test
checks that on every FLORES sentence and on every train/eval byte file.

    PROMETHEUS_DATA=<processed_dir> python tests/test_bytes_match.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prometheus.data import Corpus, flores_sentences  # noqa: E402
from prometheus.langs import EVAL_SEEN, EVAL_UNSEEN, FLORES_MODEL_EVAL  # noqa: E402


def _corpus() -> Corpus:
    root = os.environ.get("PROMETHEUS_DATA")
    if not root:
        import pytest
        pytest.skip("set PROMETHEUS_DATA to the processed data directory")
    return Corpus(Path(root))


def test_flores_tokens_cover_bytes():
    c = _corpus()
    texts, _ = flores_sentences(c, FLORES_MODEL_EVAL, 510)
    for (lang, var), ts in texts.items():
        for t in ts:
            ids = c.tokenizer.encode(t.decode("utf-8")).ids
            assert int(c.tok_bytes[ids].sum()) == len(t), f"{lang}/{var}: token bytes != text bytes"


def test_corpus_tokens_cover_bytes():
    c = _corpus()
    for split, langs in (("train", EVAL_SEEN), ("eval", EVAL_SEEN + EVAL_UNSEEN)):
        for lang in langs:
            _, _, ends = c.tokens_of(split, lang)
            assert int(ends[-1]) == len(c.bytes_of(split, lang)), f"{split}/{lang}: token bytes != file bytes"


if __name__ == "__main__":
    test_flores_tokens_cover_bytes()
    print("PASS test_flores_tokens_cover_bytes")
    test_corpus_tokens_cover_bytes()
    print("PASS test_corpus_tokens_cover_bytes")
