"""
modal_deployment/calibrate_modal.py — Compute calibration parameters on Modal GPU

Scores your chunked dataset on a Modal GPU, fits Gaussian distributions to the
human and AI score populations, and prints the CALIBRATION dict to paste into
ai_detector_modal.py (and ai_detector.py if using the same model).

Usage:
    # Default settings (Qwen/Qwen2.5-3B, T4 GPU)
    modal run modal_deployment/calibrate_modal.py \\
        --dataset dataset_chunked.json

    # Custom model and GPU
    modal run modal_deployment/calibrate_modal.py \\
        --model meta-llama/Llama-3.2-3B \\
        --gpu A10G \\
        --dataset dataset_chunked.json \\
        --output my_calibration.json \\
        --max-samples 400

Prerequisites:
    1. Install Modal:    uv add --optional modal modal
    2. Authenticate:     modal setup
    3. Prepare dataset:  python prepare_dataset.py --input raw.json --output dataset_chunked.json
    4. Run this script, then paste the printed CALIBRATION dict into ai_detector_modal.py.
"""

from __future__ import annotations

import json
import modal

# ---------------------------------------------------------------------------
# Modal image — matches ai_detector_modal.py exactly
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.47.1",
        "scipy==1.15.1",
        "pydantic==2.10.6",
        "accelerate>=0.26.0",
        "sentencepiece",
        "protobuf",
        "scikit-learn",
        "numpy",
    )
)

volume = modal.Volume.from_name("ai-detector-models", create_if_missing=True)
CACHE_PATH = "/cache"

app = modal.App("isitai-calibrate")


# ---------------------------------------------------------------------------
# GPU calibration function
# ---------------------------------------------------------------------------

@app.function(
    gpu="T4",           # overridden at call time via .with_options()
    image=image,
    volumes={CACHE_PATH: volume},
    timeout=60 * 60,    # 60 minutes — large datasets may take a while
)
def run_calibration(
    dataset: dict,
    model_name: str = "Qwen/Qwen2.5-3B",
    n_samples: int = 5,
    max_length: int = 512,
    max_samples: int = 400,
    seed: int = 42,
) -> dict:
    """Score *dataset* on a GPU and return Gaussian calibration parameters.

    This function runs inside a Modal GPU container. The scoring method is
    identical to ``_compute_discrepancy`` in ``ai_detector_modal.py``:

        discrepancy = original_log_prob_mean - mean(sampled_log_prob_means)

    Args:
        dataset: Dict with keys ``human_texts`` and ``ai_texts``, each a list
                 of ``{"id": ..., "text": ...}`` dicts. Use prepare_dataset.py
                 to generate this from raw long-form text.
        model_name: HuggingFace model identifier.
        n_samples: Token samples per text for discrepancy estimation.
        max_length: Tokeniser truncation limit.
        max_samples: Maximum texts to sample per class.
        seed: Random seed for subsampling.

    Returns:
        Dict with ``mu0``, ``sigma0``, ``mu1``, ``sigma1``, ``auroc``,
        ``human_scores``, and ``ai_scores``.
    """
    import os
    import random
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from sklearn.metrics import roc_auc_score

    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["TRANSFORMERS_CACHE"] = f"{CACHE_PATH}/transformers"
    os.environ["HF_HUB_CACHE"] = f"{CACHE_PATH}/hub"

    # ── Load model ──────────────────────────────────────────────────────────
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, cache_dir=f"{CACHE_PATH}/transformers"
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=f"{CACHE_PATH}/transformers",
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Model on: {model.device}")

    # ── Discrepancy function — identical to ai_detector_modal.py ────────────
    def compute_discrepancy(text: str) -> float:
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(model.device)

        with torch.no_grad():
            logits = model(**inputs).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs.input_ids[:, 1:].contiguous()

        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        original_mean = token_log_probs.mean().item()

        probs = torch.nn.functional.softmax(shift_logits, dim=-1)
        sampled_means = []
        for _ in range(n_samples):
            sampled_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)), num_samples=1
            ).view(probs.size(0), probs.size(1))
            sampled_log_probs = log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
            sampled_means.append(sampled_log_probs.mean().item())

        return original_mean - float(np.mean(sampled_means))

    # ── Subsample dataset ────────────────────────────────────────────────────
    random.seed(seed)
    all_human = [item["text"] for item in dataset.get("human_texts", [])]
    all_ai = [item["text"] for item in dataset.get("ai_texts", [])]

    human_texts = random.sample(all_human, min(max_samples, len(all_human)))
    ai_texts = random.sample(all_ai, min(max_samples, len(all_ai)))

    print(f"\nDataset: {len(human_texts)} human  +  {len(ai_texts)} AI")

    # ── Score texts ──────────────────────────────────────────────────────────
    def score_all(texts, label):
        scores = []
        for i, text in enumerate(texts):
            try:
                s = compute_discrepancy(text)
                scores.append(s)
            except Exception as exc:
                print(f"  [{label}] [{i+1}/{len(texts)}] ERROR: {exc}")
                continue
            if (i + 1) % 50 == 0 or i == 0 or (i + 1) == len(texts):
                print(f"  [{label}] [{i+1}/{len(texts)}]  latest: {s:.6f}")
        return scores

    print("\nScoring human texts...")
    human_scores = score_all(human_texts, "Human")

    print("\nScoring AI texts...")
    ai_scores = score_all(ai_texts, "AI")

    # ── Gaussian fit ─────────────────────────────────────────────────────────
    hu = np.array(human_scores)
    ai = np.array(ai_scores)

    mu0, sigma0 = float(np.mean(hu)), float(np.std(hu))
    mu1, sigma1 = float(np.mean(ai)), float(np.std(ai))
    separation = (mu1 - mu0) / sigma0 if sigma0 > 0 else 0.0

    labels = [0] * len(human_scores) + [1] * len(ai_scores)
    try:
        auroc = roc_auc_score(labels, human_scores + ai_scores)
    except ValueError:
        auroc = float("nan")
        print("Warning: AUROC could not be computed (only one class present in scores).")

    result = {
        "model": model_name,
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

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS")
    print("=" * 60)
    print(f"Human  mu={mu0:.6f}  sigma={sigma0:.6f}  (n={len(human_scores)})")
    print(f"AI     mu={mu1:.6f}  sigma={sigma1:.6f}  (n={len(ai_scores)})")
    print(f"Separation : {separation:.4f} sigma units")
    print(f"AUROC      : {auroc:.4f}  (1.0 = perfect)")
    print()
    print("Paste this into ai_detector_modal.py (CALIBRATION dict):")
    print()
    print("CALIBRATION = {")
    print(f'    "mu0":    {mu0},')
    print(f'    "sigma0": {sigma0},')
    print(f'    "mu1":    {mu1},')
    print(f'    "sigma1": {sigma1},')
    print("}")

    return result


# ---------------------------------------------------------------------------
# Local entrypoint — parses CLI flags, uploads dataset, calls GPU function
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main() -> None:
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(
        description="Run Fast-DetectGPT calibration on a Modal GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B",
        help="HuggingFace model name or local path.",
    )
    parser.add_argument(
        "--gpu",
        default="T4",
        choices=["T4", "L4", "A10G", "A100", "H100"],
        help="Modal GPU type.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the chunked dataset JSON (output of prepare_dataset.py).",
    )
    parser.add_argument(
        "--output",
        default="calibration_results.json",
        help="Local path to write the full calibration results JSON.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=400,
        help="Maximum texts sampled per class.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Token samples per text for discrepancy estimation.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokeniser truncation limit. Must match ai_detector_modal.py.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset subsampling.",
    )

    args = parser.parse_args()

    dataset_path = os.path.abspath(args.dataset)
    if not os.path.exists(dataset_path):
        print(f"Error: dataset file not found: {dataset_path}", file=sys.stderr)
        raise SystemExit(1)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    n_human = len(dataset.get("human_texts", []))
    n_ai = len(dataset.get("ai_texts", []))
    print(f"Loaded dataset: {n_human} human  +  {n_ai} AI chunks")
    print(f"Model : {args.model}   GPU: {args.gpu}")
    print()

    # Override GPU type based on --gpu flag
    calibrate_fn = run_calibration.with_options(gpu=args.gpu)

    result = calibrate_fn.remote(
        dataset,
        model_name=args.model,
        n_samples=args.n_samples,
        max_length=args.max_length,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    # Save results locally
    out_path = os.path.abspath(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        summary = {k: v for k, v in result.items() if k not in ("human_scores", "ai_scores")}
        json.dump(result, f, indent=2)
    print(f"\nFull results saved to: {out_path}")
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
