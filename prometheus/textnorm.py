"""Unicode normalisation and orthography variants.

Every corpus in PROMETHEUS v2 is stored in NFC. The orthography stress test
(DELPHI-O) re-writes the *same* parallel sentences four ways so that any change
in cost is caused by the writing convention alone, never by content:

  nfc       canonical composed form (what FLORES ships, what we train on)
  nfd       canonical decomposed form: every diacritic is a separate code point
  notone    tone marks removed (acute, grave, macron, circumflex, caron, tilde),
            sub-dots and language-specific letters kept: how much Yoruba and
            Igbo text online is actually written
  ascii     every diacritic and hooked letter folded to plain Latin
"""
from __future__ import annotations

import unicodedata

# Combining marks that carry lexical tone in Yoruba / Igbo / Hausa orthographies.
TONE_MARKS = {
    "̀",  # grave      (low tone)
    "́",  # acute      (high tone)
    "̂",  # circumflex (falling, Hausa pedagogical)
    "̃",  # tilde
    "̄",  # macron     (mid tone, occasionally used)
    "̌",  # caron      (rising)
}

# Letters that are not decomposable in Unicode but are folded in informal writing.
HOOKED = str.maketrans({
    "ɓ": "b", "Ɓ": "B",   # Hausa implosive b
    "ɗ": "d", "Ɗ": "D",   # Hausa implosive d
    "ƙ": "k", "Ƙ": "K",   # Hausa ejective k
    "ƴ": "y", "Ƴ": "Y",   # Hausa glottalised y (Niger)
    "ŋ": "n", "Ŋ": "N",
    "ɛ": "e", "Ɛ": "E",
    "ɔ": "o", "Ɔ": "O",
    "ʼ": "'", "’": "'",
})

VARIANTS = ("nfc", "nfd", "notone", "ascii")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_tone(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(ch for ch in decomposed if ch not in TONE_MARKS)
    return unicodedata.normalize("NFC", kept)


def ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.translate(HOOKED))
    kept = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", kept)


def variant(text: str, name: str) -> str:
    if name == "nfc":
        return nfc(text)
    if name == "nfd":
        return unicodedata.normalize("NFD", text)
    if name == "notone":
        return strip_tone(text)
    if name == "ascii":
        return ascii_fold(text)
    raise ValueError(f"unknown orthography variant {name!r}")
