"""Deterministic CPU-only sparse retrieval for timestamped memory."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata


WORD_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
CJK_PATTERN = re.compile(r"[\u3400-\u9fff]+")
QUESTION_TIME_PATTERN = re.compile(r"(?<!\d)(?:\d{1,2}:)?\d{1,3}:\d{2}(?!\d)")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "i", "in", "is", "it", "of", "on", "or",
    "that", "the", "their", "they", "this", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "with", "video", "shown", "following",
}


def sparse_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(text or "")).lower()
    tokens = [token for token in WORD_PATTERN.findall(normalized) if token not in STOPWORDS]
    for sequence in CJK_PATTERN.findall(normalized):
        chars = list(sequence)
        tokens.extend(chars)
        tokens.extend("".join(chars[index : index + 2]) for index in range(len(chars) - 1))
    return tokens


def question_timestamps(text: str) -> list[float]:
    """Parse explicit video timestamps from the question, never benchmark metadata."""

    values = []
    for token in QUESTION_TIME_PATTERN.findall(str(text or "")):
        parts = [int(part) for part in token.split(":")]
        if len(parts) == 2:
            minutes, seconds = parts
            value = minutes * 60 + seconds
        else:
            hours, minutes, seconds = parts
            value = hours * 3600 + minutes * 60 + seconds
        if seconds >= 60 or (len(parts) == 3 and minutes >= 60):
            continue
        value = float(value)
        if value not in values:
            values.append(value)
    if len(values) >= 2:
        return [min(values), (min(values) + max(values)) / 2.0, max(values)]
    return values


@dataclass
class CPUBM25Index:
    documents: list[str]
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.term_frequencies = [Counter(sparse_tokens(document)) for document in self.documents]
        self.lengths = [sum(counts.values()) for counts in self.term_frequencies]
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))
        document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for document_index, counts in enumerate(self.term_frequencies):
            document_frequency.update(counts.keys())
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((document_index, frequency))
        size = max(1, len(self.documents))
        self.idf = {
            term: math.log(1.0 + (size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        query_terms = Counter(sparse_tokens(query))
        scores = [0.0] * len(self.documents)
        norms = [
            self.k1
            * (1.0 - self.b + self.b * length / max(1.0, self.average_length))
            for length in self.lengths
        ]
        for term, query_frequency in query_terms.items():
            idf = self.idf.get(term, 0.0)
            for document_index, frequency in self.postings.get(term, []):
                scores[document_index] += (
                    idf
                    * frequency
                    * (self.k1 + 1.0)
                    / (frequency + norms[document_index])
                    * (1.0 + math.log(query_frequency))
                )
        return scores
