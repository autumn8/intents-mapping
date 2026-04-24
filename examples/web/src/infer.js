import { pipeline } from '@huggingface/transformers';
import { makeSlotExtractor } from './slots.js';

let state = null;

async function loadEngine(onProgress) {
  if (state) return state;

  const bundleResp = await fetch('/bundle.json');
  if (!bundleResp.ok) {
    throw new Error(
      `Missing /bundle.json — run 'npm run dev' (predev copies it) ` +
      `after 'intents export' from the repo root.`,
    );
  }
  const bundle = await bundleResp.json();

  // Transformers.js downloads Xenova/all-MiniLM-L6-v2 on first load and
  // caches in the browser; subsequent page loads are instant.
  const extractor = await pipeline(
    'feature-extraction',
    'Xenova/all-MiniLM-L6-v2',
    { dtype: 'q8', progress_callback: onProgress },
  );

  state = {
    bundle,
    extractor,
    extractSlots: makeSlotExtractor(bundle),
  };
  return state;
}

export async function warmup(onProgress) {
  await loadEngine(onProgress);
}

export function getBundle() {
  return state?.bundle ?? null;
}

export async function infer(text) {
  const t0 = performance.now();
  const { bundle, extractor, extractSlots } = await loadEngine();

  const out = await extractor(text, { pooling: 'mean', normalize: true });
  const q = out.data;
  const D = q.length;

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
    latencyMs: performance.now() - t0,
  };
}
