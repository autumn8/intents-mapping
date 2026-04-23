# Web example

Browser demo served by Vite. Uses
[`@huggingface/transformers`](https://www.npmjs.com/package/@huggingface/transformers)
(Transformers.js) to run the ONNX sentence encoder in WebAssembly, and the
exported `bundle.json` for exemplar embeddings + slot regex.

## Prerequisites

From the repo root:

```sh
source .venv/bin/activate
python -m intents.download_model   # one-time
intents export                     # writes ../../artefacts/bundle.json
```

## Install and run

```sh
cd examples/web
npm install
npm run dev          # opens http://localhost:5173
```

The `predev` script copies `../../artefacts/bundle.json` into `public/` so
Vite serves it. Re-run `intents export` from the repo root any time you tweak
exemplars or slot patterns — `npm run dev` will pick up the new bundle on
restart.

First page load downloads `Xenova/all-MiniLM-L6-v2` (~23 MB quantized) from
HuggingFace and caches it in the browser. Subsequent loads are instant.

## Expected latency

- Laptop CPU, WASM: 15–40 ms per query.
- Mobile browsers: 40–120 ms.
- WebGPU backend (opt-in, modern browsers): 2–3× faster than WASM.

## Files

| File                     | Purpose                                                     |
|--------------------------|-------------------------------------------------------------|
| `index.html`             | Minimal UI: text input + JSON output                        |
| `src/main.js`            | UI wiring, click handlers, warm-up                          |
| `src/infer.js`           | Model load, embedding, cosine similarity, scoring           |
| `src/slots.js`           | Slot extractors — 1:1 port of `src/intents/slots.py`        |
| `scripts/copy-bundle.js` | Copies `artefacts/bundle.json` into `public/` before dev    |
