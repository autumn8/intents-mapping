# Intents-mapping

Fast text-to-intent mapping with ONNX sentence embeddings. Classifies a string
into one of a few intents and extracts slots, in ~5 ms per query on CPU.

Hybrid NLU pipeline — few-shot embedding-based intent classification with rule-based slot filling.

Currently recognises three intents:

| Intent        | Example                              | Slots                                            |
|---------------|--------------------------------------|--------------------------------------------------|
| `pay`         | `Pay Bob R10`                        | `recipient`, `amount {value, currency}`, `asset` |
| `swap`        | `Swap R1 of USDC for btc`, `Buy 20 BTC with USDC` | `amount`, `from_token`, `to_token`, `amount_side` |
| `get_address` | `Get Bob's address`                  | `name`                                           |

Queries that don't match any intent above the 0.40 cosine threshold return
`intent: "unknown"`.

## How it works

```
query ──► tokenize ──► embed (ONNX MiniLM) ──► cosine vs exemplar matrix ──► top intent
                                                                                │
                                                                                ▼
                                                                   intent-specific slot extractor
                                                                                │
                                                                                ▼
                                                                   {intent, slots, score, ms}
```

- **Model:** `Xenova/all-MiniLM-L6-v2`, INT8-quantized ONNX (~22 MB).
- **Intent classification:** cosine similarity of the query embedding against
  a handful of hand-written exemplar phrases per intent. Adding a new intent
  is adding exemplars — no retraining.
- **Slot extraction:** deterministic regex per intent. Fast, auditable,
  trivial to port to JS/TS for browsers and React Native.

## Running locally

Requires Python 3.11+.

```sh
# 1. Create venv and install the package
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. One-time: download the ONNX model + tokenizer (~23 MB)
python -m intents.download_model

# 3. Classify some text
intents infer "Pay Bob R10"
```

When you're done, leave the venv with:

```sh
deactivate
```

Next time you come back to the project, just re-activate — no need to reinstall:

```sh
source .venv/bin/activate
intents infer "Pay Bob R10"
```

### CLI commands

Run these with the venv activated (`source .venv/bin/activate`).

```sh
# One-shot inference (prints JSON)
intents infer "Pay Bob R10"

# Benchmark — warm the model, then time N iterations
intents infer "Pay Bob R10" --warm 5 --bench 100

# Interactive REPL
intents repl

# Export a portable bundle for mobile/API clients
intents export
```

### Example output

```json
{
  "text": "Pay Bob R10",
  "intent": "pay",
  "score": 0.9925,
  "latency_ms": 5.3,
  "slots": {
    "recipient": "Bob",
    "amount": { "value": 10.0, "currency": "ZAR" },
    "asset": null
  },
  "scores": { "get_address": 0.486, "pay": 0.9925, "swap": 0.2619 }
}
```

## Performance

Measured on an Apple Silicon laptop, single-threaded CPU, 100 iterations after
a 5-iteration warm-up:

| Metric | ms     |
|--------|--------|
| mean   | ~5.3   |
| p50    | ~5.3   |
| p95    | ~5.7   |
| min    | ~5.0   |
| max    | ~6.0   |

Cold start (first call, which includes model load + exemplar embedding) is a
few hundred ms; every call after that hits the steady-state numbers above.

## Project layout

```
intents-mapping/
├── pyproject.toml
├── src/intents/
│   ├── intents.py         # intent registry + exemplar phrases
│   ├── slots.py           # per-intent regex slot extractors
│   ├── engine.py          # load model, embed, cosine, classify
│   ├── cli.py             # `intents infer | export | repl`
│   ├── export.py          # build portable bundle.json
│   └── download_model.py  # one-time model fetch
├── models/                # ONNX + tokenizer (gitignored; fetched on demand)
└── artefacts/
    └── bundle.json        # portable bundle (produced by `intents export`)
```

## Using in web, React Native, or a server API

Three integration paths. Pick based on where latency and offline support
matter most:

| Scenario                                            | Recommendation            |
|-----------------------------------------------------|---------------------------|
| Offline-capable mobile app, privacy-sensitive data  | React Native (on-device)  |
| Web app running in the browser                      | Transformers.js           |
| Server-rendered app, CLI tool, backend feature      | HTTP API                  |

### Artefacts shipped to the client

`intents export` writes [artefacts/bundle.json](artefacts/bundle.json).
Together with the two model files, that's everything a client needs:

| File                              | Size    | Purpose                                             |
|-----------------------------------|---------|-----------------------------------------------------|
| `models/onnx/model_quantized.onnx`| ~22 MB  | Sentence encoder (ONNX Runtime)                     |
| `models/tokenizer.json`           | ~695 KB | WordPiece tokenizer                                 |
| `artefacts/bundle.json`           | ~540 KB | Exemplar embeddings, labels, slot regex, assets     |

### Algorithm (same for every client)

1. Load the ONNX model (`onnxruntime-web` for browser, `onnxruntime-react-native`
   for mobile).
2. Tokenize the query using the same `tokenizer.json`.
3. Forward-pass → `last_hidden_state`. Mean-pool with the attention mask, then
   L2-normalize. That's the query embedding.
4. Matmul against `exemplar_embeddings` in `bundle.json`. Per-intent score is
   the max over that intent's exemplars.
5. If the top score is below `confidence_threshold`, return `unknown`.
   Otherwise, apply the slot regex for the winning intent — patterns and
   stopword lists are in `bundle.json`.

### Web (browser)

`@xenova/transformers` (Transformers.js) ships `Xenova/all-MiniLM-L6-v2` —
the exact model we're using — and handles tokenization + ONNX inference in
one import. Use our `bundle.json` for the exemplar embeddings and slot regex.

```js
import { pipeline } from '@xenova/transformers';
import bundle from './bundle.json';

const extractor = await pipeline(
  'feature-extraction',
  'Xenova/all-MiniLM-L6-v2',
  { quantized: true },
);

async function infer(text) {
  const out = await extractor(text, { pooling: 'mean', normalize: true });
  const q = Array.from(out.data);                    // Float32Array → [384]

  // Per-intent max cosine similarity against exemplar embeddings.
  const scores = Object.fromEntries(bundle.labels.map(l => [l, -1]));
  bundle.exemplar_embeddings.forEach((e, i) => {
    const sim = dot(q, e);                           // vectors are L2-normed
    const lab = bundle.exemplar_labels[i];
    if (sim > scores[lab]) scores[lab] = sim;
  });

  const [intent, score] = topEntry(scores);
  if (score < bundle.confidence_threshold) {
    return { intent: 'unknown', slots: {}, score };
  }
  return { intent, score, slots: extractSlots(intent, text, bundle) };
}
```

- Model + tokenizer (~23 MB) are cached by the browser after first load.
  Wrap in a service worker if you want full offline.
- Backends: ONNX Runtime Web ships WASM (default) and WebGPU (2–3× faster
  where available).
- Expected latency: 15–40 ms per query on a laptop, 40–120 ms in mobile
  browsers.

### React Native (on-device)

Use [`onnxruntime-react-native`](https://www.npmjs.com/package/onnxruntime-react-native)
to run the same ONNX model on the device. Bundle the three artefact files
with the app; no network needed at runtime.

```ts
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import bundle from './bundle.json';
import { bertTokenize } from './tokenizer';   // reads tokenizer.json → { ids, mask, typeIds }

type InferResult = {
  intent: string;
  score: number;
  slots: Record<string, unknown>;
  latencyMs: number;
};

// Lazy, cached. Load the model once and reuse the session.
const sessionPromise = InferenceSession.create(require('./model_quantized.onnx'));

export async function infer(text: string): Promise<InferResult> {
  const t0 = Date.now();
  const session = await sessionPromise;

  // 1. Tokenize → Int32 arrays of length T.
  const { ids, mask, typeIds } = bertTokenize(text);
  const T = ids.length;

  // 2. Forward pass. ONNX input names match the MiniLM model's I/O.
  const toI64 = (a: number[]) => BigInt64Array.from(a, (x) => BigInt(x));
  const feeds = {
    input_ids: new Tensor('int64', toI64(ids), [1, T]),
    attention_mask: new Tensor('int64', toI64(mask), [1, T]),
    token_type_ids: new Tensor('int64', toI64(typeIds), [1, T]),
  };
  const outputs = await session.run(feeds);
  const lastHidden = outputs.last_hidden_state.data as Float32Array;
  const [, , D] = outputs.last_hidden_state.dims as [number, number, number];

  // 3. Mean-pool over non-padding tokens, then L2 normalize → query vector q.
  const q = new Float32Array(D);
  let count = 0;
  for (let t = 0; t < T; t++) {
    if (mask[t] === 0) continue;
    count++;
    for (let d = 0; d < D; d++) q[d] += lastHidden[t * D + d];
  }
  for (let d = 0; d < D; d++) q[d] /= count || 1;
  let norm = 0;
  for (let d = 0; d < D; d++) norm += q[d] * q[d];
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < D; d++) q[d] /= norm;

  // 4. Cosine similarity vs exemplar matrix; per-intent score = max over its exemplars.
  const scores: Record<string, number> = Object.fromEntries(
    bundle.labels.map((l: string) => [l, -1]),
  );
  const exemplars = bundle.exemplar_embeddings as number[][];
  for (let i = 0; i < exemplars.length; i++) {
    const e = exemplars[i];
    let sim = 0;
    for (let d = 0; d < D; d++) sim += q[d] * e[d];
    const lab = bundle.exemplar_labels[i];
    if (sim > scores[lab]) scores[lab] = sim;
  }

  // 5. Argmax + confidence gate.
  let intent = 'unknown';
  let score = -1;
  for (const [k, v] of Object.entries(scores)) {
    if (v > score) { intent = k; score = v; }
  }
  if (score < bundle.confidence_threshold) intent = 'unknown';

  // 6. Slot extraction — deterministic regex from bundle.json.
  const slots = intent === 'unknown' ? {} : extractSlots(intent, text);

  return { intent, score, slots, latencyMs: Date.now() - t0 };
}
```

Supporting slot-extraction helpers (mirror of [src/intents/slots.py](src/intents/slots.py)):

```ts
const PAY_STOP  = new Set<string>(bundle.stopwords.pay);
const SWAP_STOP = new Set<string>(bundle.stopwords.swap);
const POSS_STOP = new Set<string>(bundle.stopwords.possessive);
const ASSETS    = new Set<string>(bundle.known_assets);
const P = bundle.slot_patterns;

const titlecase = (s: string) =>
  s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s;

function parseAmount(text: string) {
  const pre = new RegExp(P.amount_prefix, 'i').exec(text);
  if (pre) {
    const currency = pre[1].toLowerCase() === 'r' ? 'ZAR' : 'USD';
    return { value: parseFloat(pre[2]), currency };
  }
  const suf = new RegExp(P.amount_suffix, 'i').exec(text);
  if (suf) {
    const s = suf[2].toLowerCase();
    const currency = s === 'rand' || s === 'zar' ? 'ZAR' : 'USD';
    return { value: parseFloat(suf[1]), currency };
  }
  const bare = new RegExp(P.bare_number).exec(text);
  return bare ? { value: parseFloat(bare[0]), currency: null } : null;
}

const stripAmounts = (text: string) =>
  text
    .replace(new RegExp(P.amount_prefix, 'gi'), ' ')
    .replace(new RegExp(P.amount_suffix, 'gi'), ' ')
    .replace(new RegExp(P.bare_number, 'g'), ' ');

function extractAsset(text: string): string | null {
  for (const pat of [P.asset_worth, P.asset_in]) {
    const m = new RegExp(pat, 'i').exec(text);
    if (m && ASSETS.has(m[1].toUpperCase())) return m[1].toUpperCase();
  }
  const all = text.matchAll(new RegExp(P.asset_token, 'g'));
  for (const m of all) {
    const t = m[1].toUpperCase();
    if (ASSETS.has(t)) return t;
  }
  return null;
}

function extractPay(text: string) {
  const amount = parseAmount(text);
  const asset = extractAsset(text);
  const tokens = stripAmounts(text).match(/[A-Za-z]+/g) ?? [];
  let recipient: string | null = null;
  for (const t of tokens) {
    if (PAY_STOP.has(t.toLowerCase())) continue;
    if (ASSETS.has(t.toUpperCase())) continue;
    recipient = titlecase(t);
    break;
  }
  return { recipient, amount, asset };
}

function extractSwap(text: string) {
  const amount = parseAmount(text);
  const cleaned = stripAmounts(text);

  // Pick the earliest of "for"/"into"/"with"/"using"/"from" in ORIGINAL text,
  // so positions line up with the amount position for amount_side detection.
  // "with"/"using"/"from" flip which side is source.
  // Fall back to the LAST "to" (avoids infinitive "to" in "want to swap X for Y").
  const INVERSE = new Set(['with', 'using', 'from']);
  const candidates: [number, number, string][] = [];
  for (const conn of ['for', 'into', 'with', 'using', 'from']) {
    const m = new RegExp(`\\b${conn}\\b`, 'i').exec(text);
    if (m) candidates.push([m.index, m.index + m[0].length, conn]);
  }
  let connToken: string | null = null;
  let connStart = -1;
  if (candidates.length) {
    candidates.sort((a, b) => a[0] - b[0]);
    connStart = candidates[0][0];
    connToken = candidates[0][2];
  } else {
    const toMatches = [...text.matchAll(/\bto\b/gi)];
    if (toMatches.length) {
      const last = toMatches[toMatches.length - 1];
      connStart = last.index!;
      connToken = 'to';
    }
  }

  const leftIsSource = !INVERSE.has(connToken as string);

  let amountPos = -1;
  for (const pat of [P.amount_prefix, P.amount_suffix, P.bare_number]) {
    const m = new RegExp(pat, 'i').exec(text);
    if (m) { amountPos = m.index; break; }
  }

  let amount_side: string | null;
  if (amount == null) {
    amount_side = null;
  } else if (connStart < 0) {
    amount_side = 'source';
  } else {
    const amountOnLeft = amountPos < connStart;
    amount_side = amountOnLeft === leftIsSource ? 'source' : 'destination';
  }

  let left = cleaned, right = '';
  if (connToken) {
    const m = new RegExp(`\\b${connToken}\\b`, 'i').exec(cleaned);
    if (m) { left = cleaned.slice(0, m.index); right = cleaned.slice(m.index + m[0].length); }
  }

  const firstToken = (s: string): string | null => {
    for (const t of s.match(/[A-Za-z]{2,10}/g) ?? []) {
      if (!SWAP_STOP.has(t.toLowerCase())) return t.toUpperCase();
    }
    return null;
  };

  const leftTok = firstToken(left);
  const rightTok = firstToken(right);
  const from_token = leftIsSource ? leftTok : rightTok;
  const to_token   = leftIsSource ? rightTok : leftTok;

  return { amount, from_token, to_token, amount_side };
}

function extractGetAddress(text: string) {
  for (const m of text.matchAll(new RegExp(P.possessive, 'g'))) {
    if (!POSS_STOP.has(m[1].toLowerCase())) return { name: titlecase(m[1]) };
  }
  const of = new RegExp(P.of_for, 'i').exec(text);
  if (of) return { name: titlecase(of[1]) };
  return { name: null };
}

function extractSlots(intent: string, text: string) {
  switch (intent) {
    case 'pay':         return extractPay(text);
    case 'swap':        return extractSwap(text);
    case 'get_address': return extractGetAddress(text);
    default:            return {};
  }
}
```

What you port from the Python reference:
- ✅ **ONNX model** — ships as-is.
- ✅ **Cosine + threshold** — plain vector math, ~20 lines of TS.
- ✅ **Slot regex + stopwords** — all in `bundle.json`. The patterns are
  standard ECMAScript regex and work directly in JS `RegExp`. The
  `(?<![A-Za-z])` lookbehind and `['’]s` alternation are both supported in
  modern React Native JavaScript engines (Hermes 0.71+).
- ⚠️ **Tokenizer** — easiest option is
  [`@huggingface/transformers`](https://www.npmjs.com/package/@huggingface/transformers)
  (works in RN with some Metro config). Alternative: a small hand-written
  BERT WordPiece tokenizer that reads `tokenizer.json` — 150 lines of TS.

Expected latency: 10–30 ms on modern phones with the CPU execution provider;
faster if you enable the NNAPI / Core ML delegates.

### Server API

Wrap the Python engine in a thin FastAPI service and call it over HTTP from
your web / mobile client. Simplest to ship — you reuse the reference
implementation verbatim, and there's only one codebase to maintain.

```python
from fastapi import FastAPI
from intents import Engine
from pathlib import Path

app = FastAPI()
engine = Engine(Path("models"))  # loaded once at startup

@app.post("/infer")
def infer(payload: dict):
    r = engine.infer(payload["text"])
    return {
        "intent": r.intent,
        "slots": r.slots,
        "score": r.score,
        "latency_ms": r.latency_ms,
    }
```

Network round-trip adds ~30–100 ms. Use provisioned concurrency (AWS Lambda,
Cloud Run, Fly.io) to avoid cold-start spikes on the first request.

## Adding a new intent

1. Append 5–10 exemplar phrases under a new key in
   [src/intents/intents.py](src/intents/intents.py).
2. Write a slot-extraction function in [src/intents/slots.py](src/intents/slots.py)
   and register it in `EXTRACTORS`.
3. Re-run `intents export` to refresh `bundle.json`.

No training step — the exemplar embeddings are recomputed on engine startup
(and baked into the bundle on export).

## Known rough edges

- `pay` recipient is a single token — won't catch "John Doe" or lowercase-only
  first letters that aren't common English names.
- `parse_amount` prefers prefix (`R10`, `$20`) over suffix (`10 rand`) over
  bare numbers; mixed expressions like "10 USDC worth $50" pick the first
  match only.
- `swap` from/to detection assumes a single "for/to/into" connector between
  the two tokens.
