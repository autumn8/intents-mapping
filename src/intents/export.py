"""Export a portable bundle: exemplar embeddings + labels + slot patterns.

The bundle + the ONNX model + tokenizer.json are all a client (mobile/API) needs.
On-device code: load ONNX, tokenize, embed query, matmul vs exemplar_embeddings,
argmax, apply slot regex for the winning intent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .engine import CONFIDENCE_THRESHOLD, Engine
from .slots import KNOWN_ASSETS, PAY_STOPWORDS, POSSESSIVE_STOPWORDS, SWAP_STOPWORDS

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
ARTEFACT_DIR = Path(__file__).resolve().parent.parent.parent / "artefacts"


def build_bundle() -> Path:
    engine = Engine(MODEL_DIR)

    bundle = {
        "version": 1,
        "model": {
            "repo": "Xenova/all-MiniLM-L6-v2",
            "onnx_file": "onnx/model_quantized.onnx",
            "tokenizer_file": "tokenizer.json",
            "pooling": "mean",
            "normalize": "l2",
            "embedding_dim": int(engine.exemplar_matrix.shape[1]),
        },
        "labels": engine.labels,
        "exemplar_labels": engine.exemplar_labels,
        "exemplar_embeddings": engine.exemplar_matrix.astype(np.float32).tolist(),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "slot_patterns": {
            "amount_prefix": r"(?<![A-Za-z])(R|\$)\s*(\d+(?:\.\d+)?)",
            "amount_suffix": r"(\d+(?:\.\d+)?)\s*(rand|zar|dollars?|usd|bucks)\b",
            "bare_number": r"\d+(?:\.\d+)?",
            "possessive": r"\b([A-Za-z]+)['’]s\b",
            "of_for": r"\b(?:of|for)\s+([A-Za-z]+)",
            "asset_worth": r"\bworth\s+of\s+([A-Za-z]{2,6})\b",
            "asset_in": r"\bin\s+([A-Za-z]{2,6})\b",
            "asset_token": r"(?:\b|(?<=\d))([A-Za-z]{2,6})\b",
        },
        "known_assets": sorted(KNOWN_ASSETS),
        "stopwords": {
            "pay": sorted(PAY_STOPWORDS),
            "swap": sorted(SWAP_STOPWORDS),
            "possessive": sorted(POSSESSIVE_STOPWORDS),
        },
    }

    ARTEFACT_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTEFACT_DIR / "bundle.json"
    out.write_text(json.dumps(bundle, indent=2))

    print(f"Wrote {out}")
    print(f"  labels:     {engine.labels}")
    print(f"  exemplars:  {len(engine.exemplar_labels)}")
    print(f"  emb dim:    {engine.exemplar_matrix.shape[1]}")
    print(f"  onnx file:  {MODEL_DIR / 'onnx' / 'model_quantized.onnx'}")
    print(f"  tokenizer:  {MODEL_DIR / 'tokenizer.json'}")
    print(f"  bundle:     {out.stat().st_size / 1024:.1f} KB")
    return out


if __name__ == "__main__":
    build_bundle()
