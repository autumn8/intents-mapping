# React Native example

Expo app that runs the ONNX sentence encoder fully on-device via
[`onnxruntime-react-native`](https://www.npmjs.com/package/onnxruntime-react-native).
No network at inference time — everything (model, tokenizer, exemplar
embeddings) is bundled into the app.

## Prerequisites

From the repo root:

```sh
source .venv/bin/activate
python -m intents.download_model
intents export
```

You also need the Expo / native toolchain locally:

- macOS + Xcode for iOS builds
- Android Studio + SDK for Android builds
- An Expo account is optional (EAS is not required for local dev)

## Install and run

```sh
cd examples/react-native
npm install
npm start              # opens the Expo dev tools
```

The `prestart` script copies the three artefacts into `assets/` so Metro
bundles them:

```
assets/bundle.json                 (~540 KB)
assets/tokenizer.json              (~695 KB)
assets/model_quantized.onnx        (~22 MB)
```

Once the dev server is up:

- `i` — launch iOS simulator
- `a` — launch Android emulator
- Or scan the QR with Expo Go on a physical device (for simple testing; full
  ONNX Runtime requires a custom dev client, see below).

### Custom dev client

`onnxruntime-react-native` ships native modules, so plain Expo Go (which
only runs JS) can't execute it. Build a custom dev client once:

```sh
npx expo prebuild       # generates ios/ and android/
npx expo run:ios        # or: npx expo run:android
```

Subsequent JS changes reload via `npm start` as usual.

## Files

| File                       | Purpose                                                    |
|----------------------------|------------------------------------------------------------|
| `App.tsx`                  | Minimal demo UI (text input, examples, JSON output)        |
| `src/infer.ts`             | Load model, embed query, cosine similarity, classify       |
| `src/slots.ts`             | Slot extractors — 1:1 port of `src/intents/slots.py`       |
| `src/tokenizer.ts`         | Minimal WordPiece tokenizer reading `tokenizer.json`       |
| `scripts/copy-assets.js`   | Copies the three artefacts into `assets/` before bundling  |
| `metro.config.js`          | Teaches Metro to treat `.onnx` as an asset extension       |
| `app.json`                 | Registers the `onnxruntime-react-native` config plugin     |

## Expected latency

10–30 ms per query on modern phones with the CPU execution provider. Enable
the NNAPI (Android) or Core ML (iOS) execution provider in
`InferenceSession.create` options for further speed-ups.

## Troubleshooting

- **"Missing assets/..."** — run `intents export` from the repo root, then
  `npm start` again. The `prestart` hook re-copies from `../../artefacts/`
  and `../../models/`.
- **Tokenizer returns `[UNK]` for everything** — check that `tokenizer.json`
  was copied correctly; the bundled version is the one paired with MiniLM.
- **Model fails to load on simulator** — iOS simulators don't run ARM64
  kernels; use a real device or an x86_64 simulator for benchmarking.
- **Lookbehind regex errors** — requires Hermes 0.71+ or JSC. Expo SDK 51
  ships Hermes 0.74 which is fine.
