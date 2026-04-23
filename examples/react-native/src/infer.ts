import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import { Asset } from 'expo-asset';
import * as FileSystem from 'expo-file-system';
import { BertTokenizer, type Encoding } from './tokenizer';
import { makeSlotExtractor, type Slots } from './slots';

// These JSONs are bundled at build time. Metro parses them into objects at
// require-time. tokenizer.json is ~700 KB, bundle.json ~540 KB.
import tokenizerConfig from '../assets/tokenizer.json';
import bundle from '../assets/bundle.json';

const onnxAsset = require('../assets/model_quantized.onnx');

export type InferResult = {
  text: string;
  intent: string;
  score: number;
  slots: Slots;
  scores: Record<string, number>;
  latencyMs: number;
};

let state: {
  session: InferenceSession;
  tokenizer: BertTokenizer;
  extractSlots: ReturnType<typeof makeSlotExtractor>;
  D: number;
} | null = null;

async function resolveOnnxPath(): Promise<string> {
  const asset = await Asset.fromModule(onnxAsset).downloadAsync();
  if (!asset.localUri) throw new Error('Failed to resolve model asset');
  // ORT expects a filesystem path; localUri is usually a file:// URI.
  return asset.localUri.replace(/^file:\/\//, '');
}

export async function warmup(): Promise<void> {
  if (state) return;

  const onnxPath = await resolveOnnxPath();
  const session = await InferenceSession.create(onnxPath);

  // biome-ignore format: keep shape explicit
  state = {
    session,
    tokenizer: new BertTokenizer(tokenizerConfig as any),
    extractSlots: makeSlotExtractor(bundle as any),
    D: (bundle as any).model.embedding_dim,
  };
}

export async function infer(text: string): Promise<InferResult> {
  const t0 = Date.now();
  if (!state) await warmup();
  const { session, tokenizer, extractSlots, D } = state!;

  // 1. Tokenize.
  const enc: Encoding = tokenizer.encode(text);
  const T = enc.ids.length;

  // 2. Forward pass. Inputs are int64 for BERT-style models.
  const toI64 = (a: number[]) => BigInt64Array.from(a, (x) => BigInt(x));
  const feeds: Record<string, Tensor> = {
    input_ids:      new Tensor('int64', toI64(enc.ids), [1, T]),
    attention_mask: new Tensor('int64', toI64(enc.mask), [1, T]),
    token_type_ids: new Tensor('int64', toI64(enc.typeIds), [1, T]),
  };
  const outputs = await session.run(feeds);
  const lastHidden = outputs.last_hidden_state.data as Float32Array;

  // 3. Mean-pool over non-padding tokens, then L2 normalize → query vector q.
  const q = new Float32Array(D);
  let count = 0;
  for (let t = 0; t < T; t++) {
    if (enc.mask[t] === 0) continue;
    count++;
    for (let d = 0; d < D; d++) q[d] += lastHidden[t * D + d];
  }
  for (let d = 0; d < D; d++) q[d] /= count || 1;
  let norm = 0;
  for (let d = 0; d < D; d++) norm += q[d] * q[d];
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < D; d++) q[d] /= norm;

  // 4. Cosine vs exemplars, max-pool per intent.
  const labels = (bundle as any).labels as string[];
  const exemplars = (bundle as any).exemplar_embeddings as number[][];
  const exemplarLabels = (bundle as any).exemplar_labels as string[];
  const scores: Record<string, number> = Object.fromEntries(labels.map((l) => [l, -1]));
  for (let i = 0; i < exemplars.length; i++) {
    const e = exemplars[i];
    let sim = 0;
    for (let d = 0; d < D; d++) sim += q[d] * e[d];
    const lab = exemplarLabels[i];
    if (sim > scores[lab]) scores[lab] = sim;
  }

  // 5. Argmax + threshold.
  let intent = 'unknown';
  let score = -1;
  for (const [k, v] of Object.entries(scores)) {
    if (v > score) { intent = k; score = v; }
  }
  if (score < (bundle as any).confidence_threshold) intent = 'unknown';

  // 6. Slot extraction.
  const slots = intent === 'unknown' ? {} : extractSlots(intent, text);

  return { text, intent, score, slots, scores, latencyMs: Date.now() - t0 };
}
