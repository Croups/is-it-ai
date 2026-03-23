"""
modal_deployment/ai_detector_modal.py — GPU-accelerated AI detector on Modal

Deploy:
    modal deploy modal_deployment/ai_detector_modal.py

Serve (hot-reload for development):
    modal serve modal_deployment/ai_detector_modal.py

Endpoint:
    POST  /   — detect AI in text   (body: DetectRequest)
    GET   /health — health check

Configuration:
    Edit the constants in the "User-configurable settings" section below,
    then redeploy. In particular, update CALIBRATION after running
    calibrate_modal.py with your own dataset.
"""

from __future__ import annotations

import modal
from pydantic import BaseModel
from typing import List


# =============================================================================
# User-configurable settings — edit before deploying
# =============================================================================

# HuggingFace model identifier.
MODEL_NAME = "Qwen/Qwen2.5-3B"

# Modal GPU type. Options (cheapest → fastest):
#   "T4"   — $0.000164/sec, 16 GB VRAM  ← recommended starting point
#   "L4"   — $0.000222/sec, 24 GB VRAM
#   "A10G" — $0.000278/sec, 24 GB VRAM
#   "A100" — $0.000972/sec, 40 GB VRAM
GPU_TYPE = "T4"

# How long (seconds) to keep a container warm after the last request.
# Longer = fewer cold starts, higher idle cost.
SCALEDOWN_WINDOW = 300  # 5 minutes

# Maximum request processing time in seconds.
TIMEOUT = 600  # 10 minutes

# Number of samples drawn per chunk for discrepancy estimation.
# More samples → lower variance but slower per-request latency.
N_SAMPLES = 5

# Maximum tokeniser length. Keep consistent with your calibration run.
MAX_TOKEN_LENGTH = 512

# Chunk settings — must match what you used during calibrate_modal.py.
MIN_CHUNK_WORDS = 15
MAX_CHUNK_WORDS = 50
MIN_SENTENCE_WORDS = 3

# ---------------------------------------------------------------------------
# Calibration parameters
# Run calibrate_modal.py with your own dataset and paste the output here.
#
#   mu0    — human mean discrepancy
#   sigma0 — human std discrepancy
#   mu1    — AI mean discrepancy   (should be > mu0)
#   sigma1 — AI std discrepancy
# ---------------------------------------------------------------------------
CALIBRATION = {
    "mu0":    0.0,    # Human mean   — replace with your calibration output
    "sigma0": 1.0,    # Human std    — replace with your calibration output
    "mu1":    1.0,    # AI mean      — replace with your calibration output
    "sigma1": 1.0,    # AI std       — replace with your calibration output
}


# =============================================================================
# Modal infrastructure
# =============================================================================

app = modal.App("ai-detector-gpu")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "fastapi[standard]",
        "torch==2.5.1",
        "transformers==4.47.1",
        "scipy==1.15.1",
        "pydantic==2.10.6",
        "accelerate>=0.26.0",
        "sentencepiece",
        "protobuf",
        "numpy",
    )
)

# Persistent volume for caching downloaded model weights.
volume = modal.Volume.from_name("ai-detector-models", create_if_missing=True)
CACHE_PATH = "/cache"


# =============================================================================
# Request / response models
# =============================================================================

class ChunkResult(BaseModel):
    chunk_index: int
    text: str
    sentence_count: int
    word_count: int
    score: float
    ai_probability: float
    prediction: str
    confidence: float
    interpretation: str


class DetectRequest(BaseModel):
    text: str
    include_chunks: bool = True


class DetectResponse(BaseModel):
    ai_score: float
    prediction: str
    confidence: float
    raw_score: float
    total_chunks: int
    ai_chunk_count: int
    human_chunk_count: int
    total_words: int
    chunks: List[ChunkResult]


# =============================================================================
# GPU detector class
# =============================================================================

@app.cls(
    gpu=GPU_TYPE,
    image=image,
    volumes={CACHE_PATH: volume},
    timeout=TIMEOUT,
    scaledown_window=SCALEDOWN_WINDOW,
)
class AIDetector:
    """GPU-accelerated AI text detector using Fast-DetectGPT chunk scoring."""

    # ------------------------------------------------------------------
    # Sentence splitting — inlined because Modal containers cannot import
    # from the parent directory. Kept identical to chunker.py.
    # ------------------------------------------------------------------

    import re as _re
    _SENTENCE_SPLIT_RE = _re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

    def _split_sentences(self, text: str) -> List[str]:
        import re
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        parts = self._SENTENCE_SPLIT_RE.split(text)
        return [s.strip() for s in parts if s.strip() and len(s.split()) >= MIN_SENTENCE_WORDS]

    def _chunk_text(self, text: str) -> List[dict]:
        sentences = self._split_sentences(text)
        if not sentences:
            stripped = text.strip()
            return [{"text": stripped, "sentences": [stripped], "word_count": len(stripped.split())}]

        chunks: List[dict] = []
        current: List[str] = []
        current_wc = 0

        for sent in sentences:
            swc = len(sent.split())
            if current_wc + swc > MAX_CHUNK_WORDS and current_wc >= MIN_CHUNK_WORDS:
                chunks.append({"text": " ".join(current), "sentences": current.copy(), "word_count": current_wc})
                current = [sent]
                current_wc = swc
            else:
                current.append(sent)
                current_wc += swc

        if current:
            if current_wc < MIN_CHUNK_WORDS and chunks:
                last = chunks[-1]
                last["text"] += " " + " ".join(current)
                last["sentences"].extend(current)
                last["word_count"] += current_wc
            else:
                chunks.append({"text": " ".join(current), "sentences": current.copy(), "word_count": current_wc})

        return chunks or [{"text": text.strip(), "sentences": [text.strip()], "word_count": len(text.split())}]

    # ------------------------------------------------------------------
    # Model loading (runs once when the container starts)
    # ------------------------------------------------------------------

    @modal.enter()
    def load_model(self) -> None:
        import os
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        os.environ["HF_HOME"] = CACHE_PATH
        os.environ["TRANSFORMERS_CACHE"] = f"{CACHE_PATH}/transformers"
        os.environ["HF_HUB_CACHE"] = f"{CACHE_PATH}/hub"

        print(f"Loading {MODEL_NAME}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            cache_dir=f"{CACHE_PATH}/transformers",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=f"{CACHE_PATH}/transformers",
        )
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Model ready on {self.model.device}")

    # ------------------------------------------------------------------
    # Discrepancy scoring
    # ------------------------------------------------------------------

    def _compute_discrepancy(self, text: str) -> float:
        """Fast-DetectGPT: original_log_prob_mean - mean(sampled_log_prob_means).

        Higher value → model considers the token sequence highly predictable
        → AI signal.
        """
        import torch
        import numpy as np

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
        ).to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs.input_ids[:, 1:].contiguous()

        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        original_mean = token_log_probs.mean().item()

        probs = torch.nn.functional.softmax(shift_logits, dim=-1)
        sampled_means = []
        for _ in range(N_SAMPLES):
            sampled_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)), num_samples=1
            ).view(probs.size(0), probs.size(1))
            sampled_log_probs = log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
            sampled_means.append(sampled_log_probs.mean().item())

        return original_mean - float(np.mean(sampled_means))

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def _classify(self, score: float) -> dict:
        from scipy.stats import norm

        mu0, sigma0 = CALIBRATION["mu0"], CALIBRATION["sigma0"]
        mu1, sigma1 = CALIBRATION["mu1"], CALIBRATION["sigma1"]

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
    # Core detection
    # ------------------------------------------------------------------

    def _detect(self, text: str, include_chunks: bool = True) -> dict:
        import numpy as np

        if not text or not text.strip():
            raise ValueError("text must not be empty")

        raw_chunks = self._chunk_text(text)

        chunk_results = []
        for idx, chunk_data in enumerate(raw_chunks):
            score = self._compute_discrepancy(chunk_data["text"])
            cls = self._classify(score)
            chunk_results.append({
                "chunk_index": idx,
                "text": chunk_data["text"],
                "sentence_count": len(chunk_data["sentences"]),
                "word_count": chunk_data["word_count"],
                "score": round(score, 6),
                "ai_probability": round(cls["ai_probability"], 6),
                "prediction": cls["prediction"],
                "confidence": round(cls["confidence"], 4),
                "interpretation": cls["interpretation"],
            })

        total_words = sum(c["word_count"] for c in chunk_results)
        ai_chunk_count = sum(1 for c in chunk_results if c["prediction"] == "AI")

        if total_words > 0:
            weighted_ai_prob = sum(c["ai_probability"] * c["word_count"] for c in chunk_results) / total_words
            weighted_conf = sum(c["confidence"] * c["word_count"] for c in chunk_results) / total_words
            weighted_score = sum(c["score"] * c["word_count"] for c in chunk_results) / total_words
        else:
            weighted_ai_prob = weighted_conf = weighted_score = 0.0

        ai_score = round(weighted_ai_prob * 100, 1)
        prediction = "AI" if ai_score > 70 else ("Mixed" if ai_score > 40 else "Human")

        return {
            "ai_score": ai_score,
            "prediction": prediction,
            "confidence": round(weighted_conf, 4),
            "raw_score": round(weighted_score, 6),
            "total_chunks": len(chunk_results),
            "ai_chunk_count": ai_chunk_count,
            "human_chunk_count": len(chunk_results) - ai_chunk_count,
            "total_words": total_words,
            "chunks": chunk_results if include_chunks else [],
        }

    # ------------------------------------------------------------------
    # FastAPI endpoints
    # ------------------------------------------------------------------

    @modal.fastapi_endpoint(method="POST")
    def detect(self, request: DetectRequest) -> DetectResponse:
        """Detect whether *text* was AI-generated.

        Request body:
            ``{"text": "...", "include_chunks": true}``

        Returns a :class:`DetectResponse` with ``ai_score`` (0-100) and
        optional per-chunk details.
        """
        try:
            result = self._detect(request.text, include_chunks=request.include_chunks)
            return DetectResponse(**result)
        except ValueError as exc:
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            import traceback
            from fastapi import HTTPException
            raise HTTPException(
                status_code=500,
                detail=f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
            )

    @modal.fastapi_endpoint(method="GET")
    def health(self) -> dict:
        """Health check — confirms the container is warm and the model is loaded."""
        return {
            "status": "healthy",
            "model": MODEL_NAME,
            "gpu": GPU_TYPE,
            "calibration": CALIBRATION,
        }
