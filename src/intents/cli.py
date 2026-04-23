"""CLI: `intents infer 'Pay Bob R10'` and `intents export`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from .engine import Engine

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"

app = typer.Typer(add_completion=False, help="Fast text-to-intent mapping")


def _load_engine() -> Engine:
    if not (MODEL_DIR / "tokenizer.json").exists():
        typer.echo(
            f"Model files missing. Run: python -m intents.download_model", err=True
        )
        raise typer.Exit(1)
    return Engine(MODEL_DIR)


@app.command()
def infer(
    text: str = typer.Argument(..., help="Text to classify"),
    warm: int = typer.Option(
        0, "--warm", "-w", help="Warm-up iterations before the timed run"
    ),
    bench: int = typer.Option(
        0, "--bench", "-b", help="Run N timed iterations and report p50/p95/mean"
    ),
):
    """Classify TEXT into an intent with slots."""
    engine = _load_engine()

    for _ in range(warm):
        engine.infer(text)

    if bench > 0:
        latencies = []
        for _ in range(bench):
            r = engine.infer(text)
            latencies.append(r.latency_ms)
        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        mean = sum(latencies) / len(latencies)
        last = engine.infer(text)
        out = {
            "text": last.text,
            "intent": last.intent,
            "score": round(last.score, 4),
            "slots": last.slots,
            "bench": {
                "iterations": bench,
                "mean_ms": round(mean, 3),
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
                "min_ms": round(latencies[0], 3),
                "max_ms": round(latencies[-1], 3),
            },
        }
    else:
        r = engine.infer(text)
        out = {
            "text": r.text,
            "intent": r.intent,
            "score": round(r.score, 4),
            "latency_ms": round(r.latency_ms, 3),
            "slots": r.slots,
            "scores": {k: round(v, 4) for k, v in r.scores.items()},
        }

    typer.echo(json.dumps(out, indent=2))


@app.command()
def export():
    """Build a portable bundle (exemplar embeddings + labels) for API/mobile."""
    from .export import build_bundle

    build_bundle()


@app.command()
def repl():
    """Interactive loop — type text, get intent+slots+timing. Ctrl-D to exit."""
    engine = _load_engine()
    typer.echo("Loaded. Type text and press enter. Ctrl-D to exit.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            continue
        r = engine.infer(text)
        typer.echo(
            f"  intent: {r.intent}  score: {r.score:.3f}  ({r.latency_ms:.2f} ms)"
        )
        typer.echo(f"  slots:  {json.dumps(r.slots)}")


if __name__ == "__main__":
    app()
