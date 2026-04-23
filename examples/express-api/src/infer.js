import { pipeline } from '@huggingface/transformers';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { makeSlotExtractor } from './slots.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BUNDLE_PATH = path.resolve(__dirname, '../../../artefacts/bundle.json');

// Load bundle + sentence encoder. Transformers.js will pull
// Xenova/all-MiniLM-L6-v2 from HuggingFace on first run and cache locally.
let state = null;

export async function getEngine() {
  if (state) return state;

  const bundle = JSON.parse(fs.readFileSync(BUNDLE_PATH, 'utf8'));

  const extractor = await pipeline(
    'feature-extraction',
    'Xenova/all-MiniLM-L6-v2',
    { dtype: 'q8' },
  );

  state = {
    bundle,
    extractor,
    extractSlots: makeSlotExtractor(bundle),
  };
  return state;
}

export async function infer(text) {
  const t0 = Date.now();
  const { bundle, extractor, extractSlots } = await getEngine();

  // Embed the query (mean-pooled + L2-normalized 384-dim vector).
  const out = await extractor(text, { pooling: 'mean', normalize: true });
  const q = out.data;  // Float32Array[384]
  const D = q.length;

  // Per-intent max cosine similarity.
  const scores = Object.fromEntries(bundle.labels.map(l => [l, -1]));
  const exemplars = bundle.exemplar_embeddings;
  for (let i = 0; i < exemplars.length; i++) {
    const e = exemplars[i];
    let sim = 0;
    for (let d = 0; d < D; d++) sim += q[d] * e[d];
    const lab = bundle.exemplar_labels[i];
    if (sim > scores[lab]) scores[lab] = sim;
  }

  let intent = 'unknown';
  let score = -1;
  for (const [k, v] of Object.entries(scores)) {
    if (v > score) { intent = k; score = v; }
  }
  if (score < bundle.confidence_threshold) intent = 'unknown';

  const slots = intent === 'unknown' ? {} : extractSlots(intent, text);

  return {
    text,
    intent,
    score,
    slots,
    scores,
    latencyMs: Date.now() - t0,
  };
}
