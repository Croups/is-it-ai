"""
chunker.py — Sentence-aware text chunker

Single source of truth for all text splitting and chunking logic used across
ai_detector.py, calibrate_local.py, and prepare_dataset.py.

Modal deployment files inline the same logic (they cannot import from parent dirs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class ChunkerConfig:
    """Configuration for the sentence-based text chunker.

    Tune these values to match the chunk size distribution you used during
    calibration. If you recalibrate, keep these settings consistent between
    calibration and inference.
    """

    min_chunk_words: int = 15
    """Minimum words per chunk. Chunks below this are merged into the previous one."""

    max_chunk_words: int = 50
    """Maximum words per chunk. A new chunk is started when this would be exceeded."""

    min_sentence_words: int = 3
    """Sentences shorter than this word count are dropped before chunking."""


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Splits after `.`, `!`, or `?` followed by whitespace and an uppercase letter.
# This preserves common abbreviations like "Mr.", "Dr.", "U.S." that are
# followed by a lowercase letter or another uppercase-initial word that begins
# a continuation rather than a new sentence.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def split_sentences(text: str, min_words: int = 3) -> List[str]:
    """Split *text* into individual sentences.

    Args:
        text: Raw input text.
        min_words: Drop sentences with fewer words than this value.

    Returns:
        List of sentence strings, whitespace-normalised.
    """
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    parts = _SENTENCE_SPLIT_RE.split(text)
    sentences = [
        s.strip()
        for s in parts
        if s.strip() and len(s.split()) >= min_words
    ]
    return sentences


# ---------------------------------------------------------------------------
# Chunk building
# ---------------------------------------------------------------------------

def chunk_text(text: str, config: ChunkerConfig | None = None) -> List[dict]:
    """Split *text* into word-count-bounded chunks aligned to sentence boundaries.

    Each returned dict has the keys:
        - ``text``        — joined chunk string
        - ``sentences``   — list of constituent sentence strings
        - ``word_count``  — integer word count of the chunk

    If the text is too short to form even a single chunk, a single dict
    containing the whole text is returned so callers always receive a
    non-empty list.

    Args:
        text: Input text to split.
        config: Chunker settings. Uses :class:`ChunkerConfig` defaults if omitted.

    Returns:
        List of chunk dicts.
    """
    if config is None:
        config = ChunkerConfig()

    sentences = split_sentences(text, min_words=config.min_sentence_words)

    if not sentences:
        stripped = text.strip()
        return [{"text": stripped, "sentences": [stripped], "word_count": len(stripped.split())}]

    chunks: List[dict] = []
    current_sentences: List[str] = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        if (
            current_word_count + sentence_words > config.max_chunk_words
            and current_word_count >= config.min_chunk_words
        ):
            chunks.append({
                "text": " ".join(current_sentences),
                "sentences": current_sentences.copy(),
                "word_count": current_word_count,
            })
            current_sentences = [sentence]
            current_word_count = sentence_words
        else:
            current_sentences.append(sentence)
            current_word_count += sentence_words

    if current_sentences:
        if current_word_count < config.min_chunk_words and chunks:
            # Merge the tail into the previous chunk rather than leaving a tiny stub.
            last = chunks[-1]
            last["text"] += " " + " ".join(current_sentences)
            last["sentences"].extend(current_sentences)
            last["word_count"] += current_word_count
        else:
            chunks.append({
                "text": " ".join(current_sentences),
                "sentences": current_sentences.copy(),
                "word_count": current_word_count,
            })

    # Safety fallback — should not normally be reached.
    if not chunks:
        stripped = text.strip()
        chunks = [{"text": stripped, "sentences": [stripped], "word_count": len(stripped.split())}]

    return chunks
