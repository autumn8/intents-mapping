"""Inference engine: embed query, cosine vs exemplars, extract slots, time it."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .intents import INTENTS, LABELS
from .slots import extract_slots

CONFIDENCE_THRESHOLD = 0.40


@dataclass
class InferenceResult:
    text: str
    intent: str
    slots: dict
    score: float
    scores: dict[str, float]
    latency_ms: float


class Engine:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        tokenizer_path = model_dir / "tokenizer.json"
        onnx_path = model_dir / "onnx" / "model_quantized.onnx"
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Missing tokenizer at {tokenizer_path}. "
                f"Run: python -m intents.download_model"
            )
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"Missing ONNX model at {onnx_path}. "
                f"Run: python -m intents.download_model"
            )

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self.session.get_inputs()}

        self.labels: list[str] = list(LABELS)
        all_exemplars: list[str] = []
        self.exemplar_labels: list[str] = []
        for label in self.labels:
            for ex in INTENTS[label]:
                all_exemplars.append(ex)
                self.exemplar_labels.append(label)

        self.exemplar_matrix = self._embed(all_exemplars)  # (N, D)

    def _tokenize(self, texts: list[str]) -> dict[str, np.ndarray]:
        encodings = self.tokenizer.encode_batch(texts)
        max_len = max(len(e.ids) for e in encodings)
        n = len(texts)
        input_ids = np.zeros((n, max_len), dtype=np.int64)
        attention_mask = np.zeros((n, max_len), dtype=np.int64)
        token_type_ids = np.zeros((n, max_len), dtype=np.int64)
        for i, e in enumerate(encodings):
            k = len(e.ids)
            input_ids[i, :k] = e.ids
            attention_mask[i, :k] = e.attention_mask
            token_type_ids[i, :k] = e.type_ids
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }

    def _embed(self, texts: list[str]) -> np.ndarray:
        inputs = self._tokenize(texts)
        feed = {k: v for k, v in inputs.items() if k in self._input_names}
        outputs = self.session.run(None, feed)
        last_hidden = outputs[0]  # (B, T, D)
        mask = inputs["attention_mask"].astype(np.float32)[..., None]  # (B, T, 1)
        summed = (last_hidden * mask).sum(axis=1)  # (B, D)
        counts = mask.sum(axis=1).clip(min=1e-9)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-9)
        return (pooled / norms).astype(np.float32)

    def infer(self, text: str) -> InferenceResult:
        t0 = time.perf_counter_ns()
        q = self._embed([text])  # (1, D)
        sims = (q @ self.exemplar_matrix.T)[0]  # (N,)

        scores: dict[str, float] = {lab: -1.0 for lab in self.labels}
        for i, lab in enumerate(self.exemplar_labels):
            if sims[i] > scores[lab]:
                scores[lab] = float(sims[i])

        best_label = max(scores, key=scores.get)
        best_score = scores[best_label]

        if best_score < CONFIDENCE_THRESHOLD:
            intent = "unknown"
            slots: dict = {}
        else:
            intent = best_label
            slots = extract_slots(intent, text)

        t1 = time.perf_counter_ns()
        return InferenceResult(
            text=text,
            intent=intent,
            slots=slots,
            score=best_score,
            scores=scores,
            latency_ms=(t1 - t0) / 1e6,
        )
