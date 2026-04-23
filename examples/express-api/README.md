# Express API example

A small Node.js HTTP service that wraps the intents-mapping engine. Uses
[`@huggingface/transformers`](https://www.npmjs.com/package/@huggingface/transformers)
(Transformers.js) to run the ONNX sentence encoder in-process — no Python
dependency.

## Prerequisites

From the repo root:

```sh
source .venv/bin/activate
python -m intents.download_model   # one-time, ~23 MB
intents export                     # writes ../../artefacts/bundle.json
```

## Install and run

```sh
cd examples/express-api
npm install
npm start
```

First start downloads `Xenova/all-MiniLM-L6-v2` into the Transformers.js cache
(~23 MB) and pre-warms the inference session. Subsequent starts are instant.

## Use it

```sh
curl -s http://localhost:3000/infer \
  -H 'content-type: application/json' \
  -d '{"text":"Pay Bob R10"}' | jq
```

```json
{
  "text": "Pay Bob R10",
  "intent": "pay",
  "score": 0.9925,
  "slots": {
    "recipient": "Bob",
    "amount": { "value": 10, "currency": "ZAR" },
    "asset": null
  },
  "scores": { "get_address": 0.486, "pay": 0.9925, "swap": 0.2619 },
  "latencyMs": 14
}
```

## Files

| File                    | Purpose                                                     |
|-------------------------|-------------------------------------------------------------|
| `src/server.js`         | Express routes (`POST /infer`, `GET /health`)               |
| `src/infer.js`          | Model load, query embedding, cosine similarity, scoring     |
| `src/slots.js`          | Slot extractors — 1:1 port of `src/intents/slots.py`        |
