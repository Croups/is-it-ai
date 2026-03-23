"""
prepare_dataset.py — Chunk a raw dataset JSON into calibration-ready pieces

Takes a dataset with long texts and splits every entry into sentence-aligned
chunks so the calibration scripts can score each chunk individually. This
gives the calibration a more granular signal and better matches the chunk
sizes used at inference time.

Input JSON format:
    {
        "human_texts": [
            {"id": "h1", "text": "...", "source": "optional-label"},
            ...
        ],
        "ai_texts": [
            {"id": "a1", "text": "...", "source": "optional-label"},
            ...
        ]
    }

Output JSON format (same structure, one entry per chunk):
    {
        "human_texts": [
            {"id": "h1_chunk_1", "text": "...", "word_count": 42, "source": "optional-label"},
            ...
        ],
        "ai_texts": [...]
    }

Usage:
    python prepare_dataset.py --input dataset.json --output dataset_chunked.json
    python prepare_dataset.py --input dataset.json --output dataset_chunked.json \\
        --min-words 20 --max-words 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from chunker import ChunkerConfig, chunk_text


def _chunk_item(item: dict, config: ChunkerConfig) -> List[dict]:
    """Return a list of chunk dicts derived from a single dataset entry."""
    base_id = str(item.get("id", "item"))
    text = str(item.get("text") or "").strip()
    source = item.get("source")

    if not text:
        return []

    chunks = chunk_text(text, config)
    result = []
    for idx, chunk in enumerate(chunks, start=1):
        if not chunk["text"]:
            continue
        entry: dict = {
            "id": f"{base_id}_chunk_{idx}",
            "text": chunk["text"],
            "word_count": chunk["word_count"],
        }
        if source is not None:
            entry["source"] = source
        result.append(entry)

    return result


def chunk_dataset(src: Path, dst: Path, config: ChunkerConfig) -> Dict[str, tuple[int, int]]:
    """Chunk all entries in *src* and write the result to *dst*.

    Returns a summary dict::
        {
            "human": (original_count, chunk_count),
            "ai":    (original_count, chunk_count),
        }
    """
    data = json.loads(src.read_text(encoding="utf-8"))

    human_src: list = data.get("human_texts") or []
    ai_src: list = data.get("ai_texts") or []

    human_chunks: List[dict] = []
    ai_chunks: List[dict] = []

    for item in human_src:
        human_chunks.extend(_chunk_item(item, config))

    for item in ai_src:
        ai_chunks.extend(_chunk_item(item, config))

    output = {"human_texts": human_chunks, "ai_texts": ai_chunks}
    dst.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "human": (len(human_src), len(human_chunks)),
        "ai": (len(ai_src), len(ai_chunks)),
    }


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Chunk a raw dataset JSON into calibration-ready pieces.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Path to the raw dataset JSON file.")
    parser.add_argument("--output", required=True, help="Where to write the chunked dataset JSON.")
    parser.add_argument(
        "--min-words",
        type=int,
        default=15,
        help="Minimum words per chunk (chunks below this are merged into the previous one).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=50,
        help="Maximum words per chunk (a new chunk starts when this would be exceeded).",
    )
    parser.add_argument(
        "--min-sentence-words",
        type=int,
        default=3,
        help="Drop sentences shorter than this word count.",
    )

    args = parser.parse_args(argv)

    src = Path(args.input).resolve()
    dst = Path(args.output).resolve()

    if not src.exists():
        print(f"Error: input file not found: {src}", file=sys.stderr)
        raise SystemExit(1)

    config = ChunkerConfig(
        min_chunk_words=args.min_words,
        max_chunk_words=args.max_words,
        min_sentence_words=args.min_sentence_words,
    )

    print(f"Chunking dataset: {src}")
    print(f"  min_words={config.min_chunk_words}  max_words={config.max_chunk_words}")

    summary = chunk_dataset(src, dst, config)
    h_src, h_chunks = summary["human"]
    a_src, a_chunks = summary["ai"]

    print(f"\nHuman : {h_src:>5} texts  →  {h_chunks:>6} chunks")
    print(f"AI    : {a_src:>5} texts  →  {a_chunks:>6} chunks")
    print(f"Total : {h_src + a_src:>5} texts  →  {h_chunks + a_chunks:>6} chunks")
    print(f"\nWritten to: {dst}")


if __name__ == "__main__":
    main()
