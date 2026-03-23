"""
models.py — Shared Pydantic models for AI detection results

These models are used by ai_detector.py and calibrate_local.py.
Modal deployment files (modal_deployment/) inline equivalent models
because they cannot import from the parent directory.
"""

from __future__ import annotations

from typing import List
from pydantic import BaseModel


class ChunkResult(BaseModel):
    """Detection result for a single text chunk."""

    chunk_index: int
    """Zero-based position of this chunk in the original text."""

    text: str
    """The chunk text."""

    sentence_count: int
    """Number of sentences in this chunk."""

    word_count: int
    """Number of words in this chunk."""

    score: float
    """Raw Fast-DetectGPT discrepancy score.

    Computed as ``original_log_prob_mean - mean(sampled_log_prob_means)``.
    Higher values indicate the model assigns relatively high probability to
    the original token sequence compared to random samples — a signal of
    AI-generated text.
    """

    ai_probability: float
    """Bayesian probability this chunk was AI-generated (0.0 – 1.0)."""

    prediction: str
    """'AI' or 'Human'."""

    confidence: float
    """How far the prediction is from the decision boundary (0.0 – 1.0)."""

    interpretation: str
    """Human-readable label, e.g. 'Probably AI'."""


class FullDetectionResult(BaseModel):
    """Aggregated detection result for a complete piece of text."""

    # ------------------------------------------------------------------
    # Top-level scores
    # ------------------------------------------------------------------

    ai_score: float
    """Weighted-average AI probability across all chunks, expressed as a
    percentage (0 – 100). Use this as the primary decision signal."""

    prediction: str
    """Overall prediction: 'AI', 'Human', or 'Mixed'."""

    confidence: float
    """Weighted-average confidence across chunks (0.0 – 1.0)."""

    raw_score: float
    """Weighted-average raw discrepancy score across chunks."""

    # ------------------------------------------------------------------
    # Chunk-level statistics
    # ------------------------------------------------------------------

    total_chunks: int
    """Total number of chunks the text was split into."""

    ai_chunk_count: int
    """Number of chunks predicted as AI."""

    human_chunk_count: int
    """Number of chunks predicted as Human."""

    total_words: int
    """Total word count across all chunks."""

    # ------------------------------------------------------------------
    # Per-chunk details
    # ------------------------------------------------------------------

    chunks: List[ChunkResult]
    """Per-chunk results. Useful for highlighting AI-written passages."""
