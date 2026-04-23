"""One-time: download the quantized ONNX MiniLM + tokenizer from HuggingFace."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Xenova/all-MiniLM-L6-v2"
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"

FILES = [
    "tokenizer.json",
    "onnx/model_quantized.onnx",
]


def download() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        path = hf_hub_download(repo_id=REPO_ID, filename=f, local_dir=str(MODEL_DIR))
        print(f"  {f} -> {path}")
    print(f"Model ready at {MODEL_DIR}")
    return MODEL_DIR


if __name__ == "__main__":
    download()
