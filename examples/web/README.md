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

## Voice input

Tap the 🎤 button to speak a query. The demo uses the browser's built-in
[Web Speech API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API)
— no model download, no extra deps, no network round-trip to a cloud STT.

Supported in Chrome, Edge, and Safari (iOS 14.5+). Firefox does not ship
SpeechRecognition; the mic button is disabled there.

The voice path is designed to be cross-platform:

```
┌───────────────┐    ┌──────────────┐    ┌────────────────┐
│ ASR adapter   │ ─► │ normalize    │ ─► │ infer()        │
│ (src/asr.js)  │    │ (normalize.js)│   │ (unchanged)    │
└───────────────┘    └──────────────┘    └────────────────┘
```

- `src/asr.js` exposes `createAsr()` returning `{ isSupported, start, stop }`.
  The web build wraps `window.SpeechRecognition`. For React Native, swap in
  `@react-native-voice/voice` or a Whisper runtime behind the same interface.
  For a Node/server build, wrap a streaming STT client (Deepgram, Whisper,
  AssemblyAI) in the same shape.
- `src/normalize.js` fixes the three most common ASR failure modes in this
  grammar:
  1. **Spaced-letter tickers** — `"U S D C"` / `"B. T. C."` → `"USDC"` /
     `"BTC"` when the joined form is in `bundle.known_assets`.
  2. **Phonetic confusion** — `"Play Bob R10"` → `"Pay Bob R10"`. "Play" is
     almost always a mishearing of "Pay" in a payments grammar; without
     this, the intent still lands on `pay` but the recipient slot becomes
     `"Play"` instead of `"Bob"`.
  3. **Word-numbers** — `"ten rand"` → `"10 rand"`, `"one hundred and fifty
     rand"` → `"150 rand"`, `"twenty-five"` → `"25"`. The slot regex only
     matches digits, so word-numbers would otherwise return a null amount.
     Supports units, tens, hundreds, and thousands; `"a hundred"` counts
     as 100.
- `infer()` is untouched — the intents engine just sees cleaned text.

## Files

| File                     | Purpose                                                     |
|--------------------------|-------------------------------------------------------------|
| `index.html`             | Minimal UI: text input + mic + JSON output                  |
| `src/main.js`            | UI wiring, click handlers, warm-up, voice pipeline          |
| `src/infer.js`           | Model load, embedding, cosine similarity, scoring           |
| `src/slots.js`           | Slot extractors — 1:1 port of `src/intents/slots.py`        |
| `src/asr.js`             | Cross-platform ASR adapter (Web Speech implementation)      |
| `src/normalize.js`       | Transcript cleanup (spaced-letter ticker collapse)          |
| `scripts/copy-bundle.js` | Copies `artefacts/bundle.json` into `public/` before dev    |
