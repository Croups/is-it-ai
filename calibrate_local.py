"""
calibrate_local.py — Compute calibration parameters on your local machine

Scores a chunked dataset with the chosen HuggingFace model, fits Gaussian
distributions to the human and AI score populations, and prints the
CALIBRATION dict you need to paste into ai_detector.py.

Prerequisites:
    1. Prepare a chunked dataset:
           python prepare_dataset.py --input dataset.json --output dataset_chunked.json

    2. Run calibration:
           python calibrate_local.py \\
               --model Qwen/Qwen2.5-3B \\
               --dataset dataset_chunked.json \\
               --output calibration_results.json

    3. Copy the printed CALIBRATION dict into ai_detector.py.

Dataset format (use prepare_dataset.py to generate):
    {
        "human_texts": [{"id": "h1", "text": "..."}],
        "ai_texts":    [{"id": "a1", "text": "..."}]
    }
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Discrepancy scoring
# ---------------------------------------------------------------------------

def compute_discrepancy(
    text: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    n_samples: int = 5,
    max_length: int = 512,
) -> float:
    """Compute Fast-DetectGPT discrepancy for *text*.

    Returns ``original_log_prob_mean - mean(sampled_log_prob_means)``.
    Higher values → model treats the text as more predictable → AI signal.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = inputs.input_ids[:, 1:].contiguous()

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)

    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    original_mean = token_log_probs.mean().item()

    probs = torch.nn.functional.softmax(shift_logits, dim=-1)
    sampled_means: List[float] = []
    for _ in range(n_samples):
        sampled_tokens = torch.multinomial(
            probs.view(-1, probs.size(-1)), num_samples=1
        ).view(probs.size(0), probs.size(1))
        sampled_log_probs = log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
        sampled_means.append(sampled_log_probs.mean().item())

    return original_mean - float(np.mean(sampled_means))


# ---------------------------------------------------------------------------
# Scoring loop
# ---------------------------------------------------------------------------

def score_texts(
    texts: List[str],
    label: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    n_samples: int,
    max_length: int,
) -> List[float]:
    """Score every entry in *texts* and return a list of discrepancy values."""
    scores: List[float] = []
    total = len(texts)
    for i, text in enumerate(texts):
        try:
            s = compute_discrepancy(text, model, tokenizer, n_samples, max_length)
            scores.append(s)
        except Exception as exc:
            print(f"  [{label}] [{i+1}/{total}] ERROR: {exc}")
            continue
        if (i + 1) % 50 == 0 or i == 0 or (i + 1) == total:
            print(f"  [{label}] [{i+1}/{total}]  latest score: {s:.6f}")
    return scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute Fast-DetectGPT calibration parameters locally.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B",
        help="HuggingFace model name or local path.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the chunked dataset JSON (output of prepare_dataset.py).",
    )
    parser.add_argument(
        "--output",
        default="calibration_results.json",
        help="Where to save full calibration results (scores + parameters).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Maximum number of texts to sample per class. "
             "Using all available data gives the most reliable fit.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Token samples per text for discrepancy estimation. "
             "More samples → lower variance but slower.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokeniser truncation limit. Should match the inference setting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset subsampling.",
    )

    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.exists():
        print(f"Error: dataset file not found: {dataset_path}", file=sys.stderr)
        raise SystemExit(1)

    # ── Load dataset ────────────────────────────────────────────────────────
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_human = [item["text"] for item in data.get("human_texts", [])]
    all_ai = [item["text"] for item in data.get("ai_texts", [])]

    random.seed(args.seed)
    human_texts = random.sample(all_human, min(args.max_samples, len(all_human)))
    ai_texts = random.sample(all_ai, min(args.max_samples, len(all_ai)))

    print(f"Dataset  : {dataset_path.name}")
    print(f"Model    : {args.model}")
    print(f"Samples  : {len(human_texts)} human  +  {len(ai_texts)} AI")
    print(f"n_samples: {args.n_samples}   max_length: {args.max_length}")
    print()

    # ── Load model ──────────────────────────────────────────────────────────
    print(f"Loading {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Model on: {model.device}\n")

    # ── Score texts ─────────────────────────────────────────────────────────
    print("Scoring human texts...")
    human_scores = score_texts(
        human_texts, "Human", model, tokenizer, args.n_samples, args.max_length
    )
    print(f"\nScoring AI texts...")
    ai_scores = score_texts(
        ai_texts, "AI", model, tokenizer, args.n_samples, args.max_length
    )

    if not human_scores or not ai_scores:
        print("\nError: not enough scores collected. Check your dataset.", file=sys.stderr)
        raise SystemExit(1)

    # ── Gaussian fit ────────────────────────────────────────────────────────
    hu = np.array(human_scores)
    ai = np.array(ai_scores)

    mu0, sigma0 = float(np.mean(hu)), float(np.std(hu))
    mu1, sigma1 = float(np.mean(ai)), float(np.std(ai))

    separation = (mu1 - mu0) / sigma0 if sigma0 > 0 else 0.0

    labels = [0] * len(human_scores) + [1] * len(ai_scores)
    combined = human_scores + ai_scores
    try:
        auroc = roc_auc_score(labels, combined)
    except ValueError:
        auroc = float("nan")
        print("Warning: AUROC could not be computed (only one class present in scores).")

    # ── Print results ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS")
    print("=" * 60)
    print(f"Human  mu={mu0:.6f}  sigma={sigma0:.6f}  (n={len(human_scores)})")
    print(f"AI     mu={mu1:.6f}  sigma={sigma1:.6f}  (n={len(ai_scores)})")
    print(f"Separation (sigma units): {separation:.4f}")
    print(f"AUROC : {auroc:.4f}  (1.0 = perfect, 0.5 = random)")
    print()
    print("Paste this into ai_detector.py (DEFAULT_CALIBRATION):")
    print()
    print("DEFAULT_CALIBRATION = {")
    print(f'    "mu0":    {mu0},')
    print(f'    "sigma0": {sigma0},')
    print(f'    "mu1":    {mu1},')
    print(f'    "sigma1": {sigma1},')
    print("}")

    # ── Save results ─────────────────────────────────────────────────────────
    output = {
        "model": args.model,
        "mu0": mu0,
        "sigma0": sigma0,
        "mu1": mu1,
        "sigma1": sigma1,
        "separation": separation,
        "auroc": auroc,
        "n_human": len(human_scores),
        "n_ai": len(ai_scores),
        "human_scores": human_scores,
        "ai_scores": ai_scores,
    }
    out_path = Path(args.output).resolve()
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nFull results saved to: {out_path}")


if __name__ == "__main__":
    main()
