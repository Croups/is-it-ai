"""
ai_detector.py — Local CPU/GPU AI text detector

Implements chunk-based AI text detection using the Fast-DetectGPT algorithm.
Text is split into sentence-aligned chunks; each chunk receives an independent
discrepancy score; chunk scores are aggregated into a final AI probability.

Quick start:
    from ai_detector import AIDetector

    detector = AIDetector()  # lazy-loads model on first call
    result = detector.detect_full("Your text here...")
    print(result.ai_score)        # e.g. 82.3  (percentage, 0-100)
    print(result.prediction)      # 'AI', 'Human', or 'Mixed'

Calibration:
    The CALIBRATION dict below holds the Gaussian distribution parameters
    (mu, sigma) for human-written and AI-generated text. The default values
    are placeholders — run calibrate_local.py with your own dataset to obtain
    values that match your target model and domain:

        python calibrate_local.py \\
            --model Qwen/Qwen2.5-3B \\
            --dataset dataset_chunked.json \\
            --output calibration_results.json

    Then paste the printed CALIBRATION dict here.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

from chunker import ChunkerConfig, chunk_text
from models import ChunkResult, FullDetectionResult

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Default calibration parameters
# ---------------------------------------------------------------------------
# These values were produced by running calibrate_local.py on a T4 GPU with
# Qwen/Qwen2.5-3B (float16) using sentence-aligned chunks of 15-50 words.
#
# Replace them with your own values after running calibrate_local.py or
# calibrate_modal.py on a dataset that matches your use case.
#
# Fields:
#   mu0    — mean discrepancy score for human-written text
#   sigma0 — std dev of discrepancy scores for human-written text
#   mu1    — mean discrepancy score for AI-generated text
#   sigma1 — std dev of discrepancy scores for AI-generated text
#
# Important: AI text should have mu1 > mu0 (higher discrepancy).
# If that is not the case your calibration dataset may be mislabelled.

DEFAULT_CALIBRATION: Dict[str, float] = {
    "mu0":    0.0,    # Human mean   — replace with your calibration output
    "sigma0": 1.0,    # Human std    — replace with your calibration output
    "mu1":    1.0,    # AI mean      — replace with your calibration output
    "sigma1": 1.0,    # AI std       — replace with your calibration output
}

DEFAULT_MODEL = "Qwen/Qwen2.5-3B"


# ---------------------------------------------------------------------------
# Detector class
# ---------------------------------------------------------------------------

class AIDetector:
    """Chunk-based AI text detector using Fast-DetectGPT discrepancy scoring.

    Args:
        model_name: HuggingFace model identifier.
        calibration: Dict with keys ``mu0``, ``sigma0``, ``mu1``, ``sigma1``.
            Defaults to :data:`DEFAULT_CALIBRATION`.
        chunker_config: Settings controlling how text is split into chunks.
            Defaults to :class:`~chunker.ChunkerConfig` with 15–50 word chunks.
        n_samples: Number of token samples drawn per chunk to estimate the
            expected log-probability of random samples. Higher values reduce
            variance but increase inference time.
        lazy_load: If ``True`` (default), the model is loaded on the first call
            to :meth:`detect_full` rather than at construction time.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        calibration: Optional[Dict[str, float]] = None,
        chunker_config: Optional[ChunkerConfig] = None,
        n_samples: int = 5,
        lazy_load: bool = True,
    ) -> None:
        self.model_name = model_name
        self.calibration = calibration or DEFAULT_CALIBRATION
        self.chunker_config = chunker_config or ChunkerConfig()
        self.n_samples = n_samples

        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self._loaded = False

        if not lazy_load:
            self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        if self._loaded:
            return

        print(f"Loading {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self._loaded = True
        print(f"Model loaded on device: {self.model.device}")

    # ------------------------------------------------------------------
    # Discrepancy scoring — core of Fast-DetectGPT
    # ------------------------------------------------------------------

    def _compute_discrepancy(self, text: str, max_length: int = 512) -> float:
        """Compute the Fast-DetectGPT sampling discrepancy for *text*.

        The discrepancy is defined as::

            d = log p(x) - E[log p(x̃)]

        where ``x`` is the original token sequence and ``x̃`` is a sequence
        obtained by sampling one token per position from the model's output
        distribution.

        AI-generated text tends to sit near local maxima of the model's
        probability surface, so ``log p(x)`` is relatively high compared to
        nearby samples, yielding a **positive** discrepancy.

        Human text is more varied and does not sit at local maxima, so the
        discrepancy is typically near zero or negative.

        Args:
            text: Text to score.
            max_length: Tokeniser truncation limit.

        Returns:
            Scalar discrepancy value (higher → more likely AI).
        """
        assert self.model is not None and self.tokenizer is not None

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs.input_ids[:, 1:].contiguous()

        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)

        # log p(x): mean token log-probability of the original sequence
        token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        original_mean = token_log_probs.mean().item()

        # E[log p(x̃)]: expected mean log-probability of sampled sequences
        probs = torch.nn.functional.softmax(shift_logits, dim=-1)
        sampled_means: List[float] = []
        for _ in range(self.n_samples):
            sampled_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)), num_samples=1
            ).view(probs.size(0), probs.size(1))
            sampled_log_probs = log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
            sampled_means.append(sampled_log_probs.mean().item())

        discrepancy = original_mean - float(np.mean(sampled_means))
        return discrepancy

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def _classify(self, score: float) -> dict:
        """Map a raw discrepancy *score* to a Bayesian classification result."""
        mu0, sigma0 = self.calibration["mu0"], self.calibration["sigma0"]
        mu1, sigma1 = self.calibration["mu1"], self.calibration["sigma1"]

        p_human = norm.pdf(score, mu0, sigma0)
        p_ai = norm.pdf(score, mu1, sigma1)

        ai_probability = p_ai / (p_ai + p_human) if (p_ai + p_human) > 0 else 0.5
        prediction = "AI" if ai_probability > 0.5 else "Human"
        confidence = abs(ai_probability - 0.5) * 2

        if ai_probability > 0.9:
            interpretation = "Very likely AI"
        elif ai_probability > 0.7:
            interpretation = "Probably AI"
        elif ai_probability > 0.5:
            interpretation = "Possibly AI"
        elif ai_probability > 0.3:
            interpretation = "Possibly Human"
        elif ai_probability > 0.1:
            interpretation = "Probably Human"
        else:
            interpretation = "Very likely Human"

        return {
            "ai_probability": ai_probability,
            "prediction": prediction,
            "confidence": confidence,
            "interpretation": interpretation,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_full(self, text: str) -> FullDetectionResult:
        """Run chunk-based AI detection on *text*.

        Args:
            text: The text to analyse.

        Returns:
            :class:`~models.FullDetectionResult` with an overall ``ai_score``
            (0–100 percentage) and per-chunk details.

        Raises:
            ValueError: If *text* is empty.
        """
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        if not self._loaded:
            self._load_model()

        raw_chunks = chunk_text(text, self.chunker_config)

        chunk_results: List[ChunkResult] = []
        for idx, chunk_data in enumerate(raw_chunks):
            score = self._compute_discrepancy(chunk_data["text"])
            cls = self._classify(score)
            chunk_results.append(ChunkResult(
                chunk_index=idx,
                text=chunk_data["text"],
                sentence_count=len(chunk_data["sentences"]),
                word_count=chunk_data["word_count"],
                score=round(score, 6),
                ai_probability=round(cls["ai_probability"], 6),
                prediction=cls["prediction"],
                confidence=round(cls["confidence"], 4),
                interpretation=cls["interpretation"],
            ))

        total_words = sum(c.word_count for c in chunk_results)
        ai_chunk_count = sum(1 for c in chunk_results if c.prediction == "AI")

        if total_words > 0:
            weighted_ai_prob = (
                sum(c.ai_probability * c.word_count for c in chunk_results) / total_words
            )
            weighted_confidence = (
                sum(c.confidence * c.word_count for c in chunk_results) / total_words
            )
            weighted_raw_score = (
                sum(c.score * c.word_count for c in chunk_results) / total_words
            )
        else:
            weighted_ai_prob = weighted_confidence = weighted_raw_score = 0.0

        ai_score = round(weighted_ai_prob * 100, 1)

        if ai_score > 70:
            prediction = "AI"
        elif ai_score > 40:
            prediction = "Mixed"
        else:
            prediction = "Human"

        return FullDetectionResult(
            ai_score=ai_score,
            prediction=prediction,
            confidence=round(weighted_confidence, 4),
            raw_score=round(weighted_raw_score, 6),
            total_chunks=len(chunk_results),
            ai_chunk_count=ai_chunk_count,
            human_chunk_count=len(chunk_results) - ai_chunk_count,
            total_words=total_words,
            chunks=chunk_results,
        )

    def get_ai_score(self, text: str) -> float:
        """Return only the overall AI score (0–100 percentage)."""
        return self.detect_full(text).ai_score

    def is_ai_generated(self, text: str, threshold: float = 50.0) -> bool:
        """Return ``True`` if the AI score exceeds *threshold* (default 50)."""
        return self.get_ai_score(text) > threshold


# ---------------------------------------------------------------------------
# Singleton helpers
# ---------------------------------------------------------------------------

_default_detector: Optional[AIDetector] = None


def get_detector() -> AIDetector:
    """Return the module-level singleton :class:`AIDetector` instance."""
    global _default_detector
    if _default_detector is None:
        _default_detector = AIDetector()
    return _default_detector


def detect_full(text: str) -> FullDetectionResult:
    """Convenience wrapper around :meth:`AIDetector.detect_full`."""
    return get_detector().detect_full(text)


def get_ai_score(text: str) -> float:
    """Convenience wrapper — returns AI score as a percentage (0–100)."""
    return get_detector().get_ai_score(text)


def is_ai_generated(text: str, threshold: float = 50.0) -> bool:
    """Convenience wrapper — returns ``True`` if text is likely AI-generated."""
    return get_detector().is_ai_generated(text, threshold)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python ai_detector.py 'Your text here...'")
        print("  python ai_detector.py --file essay.txt")
        print("  python ai_detector.py --json essay.txt    (JSON output)")
        sys.exit(1)

    if sys.argv[1] == "--file" and len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as f:
            text = f.read()
    elif sys.argv[1] == "--json" and len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as f:
            text = f.read()
        result = detect_full(text)
        print(result.model_dump_json(indent=2))
        sys.exit(0)
    else:
        text = " ".join(sys.argv[1:])

    print(f"\nAnalysing {len(text.split())} words...\n")
    result = detect_full(text)

    print("=" * 60)
    icon = "AI" if result.prediction == "AI" else ("~" if result.prediction == "Mixed" else "Human")
    print(f"[{icon}]  {result.ai_score:.1f}% AI  |  confidence {result.confidence:.0%}")
    print(f"Chunks: {result.ai_chunk_count} AI / {result.human_chunk_count} Human"
          f"  (total {result.total_chunks})")
    print("=" * 60)
    for chunk in result.chunks:
        prefix = "[AI]  " if chunk.prediction == "AI" else "[Hum] "
        preview = chunk.text[:70] + ("..." if len(chunk.text) > 70 else "")
        print(f"\n{prefix}Chunk {chunk.chunk_index + 1}  {chunk.ai_probability:.0%}  score={chunk.score:.4f}")
        print(f'  "{preview}"')
    print()
