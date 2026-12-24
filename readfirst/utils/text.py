"""Lexical helpers shared by retrieval and by the visual loop.
"""

from __future__ import annotations

from readfirst.memory.index import STOPWORDS
import re


_LATIN_WORD_RE = re.compile(r"[a-z]{4,}")


_CJK_CHAR_RE = re.compile(r"[㐀-鿿]")


def content_words(text: str) -> set[str]:
    lowered = str(text or "").casefold()
    latin = {word for word in _LATIN_WORD_RE.findall(lowered) if word not in STOPWORDS}
    cjk = set(_CJK_CHAR_RE.findall(lowered))
    return latin | cjk


__all__ = [
    "content_words",
]
