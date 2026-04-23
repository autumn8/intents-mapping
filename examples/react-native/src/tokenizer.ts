// Minimal BERT WordPiece tokenizer matching the encoding produced by
// HuggingFace's `tokenizers` library for `bert-base-uncased` / MiniLM.
//
// Why hand-roll it: `@huggingface/transformers` has compatibility caveats in
// bare React Native. This is ~60 lines, has no deps, and is deterministic.

type TokenizerJson = {
  added_tokens: Array<{ id: number; content: string }>;
  model: {
    type: string;
    unk_token: string;
    continuing_subword_prefix?: string;
    vocab: Record<string, number>;
  };
};

export type Encoding = { ids: number[]; mask: number[]; typeIds: number[] };

export class BertTokenizer {
  private readonly vocab: Record<string, number>;
  private readonly clsId: number;
  private readonly sepId: number;
  private readonly unkId: number;
  private readonly prefix: string;

  constructor(config: TokenizerJson) {
    this.vocab = config.model.vocab;
    this.prefix = config.model.continuing_subword_prefix ?? '##';
    const specials = Object.fromEntries(
      (config.added_tokens ?? []).map((t) => [t.content, t.id]),
    );
    this.clsId = specials['[CLS]'] ?? this.vocab['[CLS]'];
    this.sepId = specials['[SEP]'] ?? this.vocab['[SEP]'];
    this.unkId = specials['[UNK]'] ?? this.vocab['[UNK]'];
  }

  encode(text: string): Encoding {
    // 1. Lowercase + strip accents (BertNormalizer, uncased).
    const normalized = text
      .toLowerCase()
      .normalize('NFD')
      .replace(/\p{Diacritic}/gu, '');

    // 2. Pre-tokenize: whitespace split, then isolate punctuation/symbols.
    const words: string[] = [];
    for (const chunk of normalized.split(/\s+/)) {
      if (!chunk) continue;
      // Split on any non-alphanumeric-underscore so punctuation becomes its own token.
      for (const piece of chunk.split(/([^\p{L}\p{N}_])/u)) {
        if (piece) words.push(piece);
      }
    }

    // 3. WordPiece: greedy longest-match per word.
    const pieceIds: number[] = [];
    for (const word of words) {
      const subs: number[] = [];
      let start = 0;
      let ok = true;
      while (start < word.length) {
        let end = word.length;
        let matchedId = -1;
        while (start < end) {
          const sub = start === 0 ? word.slice(start, end) : this.prefix + word.slice(start, end);
          const id = this.vocab[sub];
          if (id !== undefined) { matchedId = id; break; }
          end--;
        }
        if (matchedId < 0) { ok = false; break; }
        subs.push(matchedId);
        start = end;
      }
      pieceIds.push(...(ok ? subs : [this.unkId]));
    }

    const ids = [this.clsId, ...pieceIds, this.sepId];
    return {
      ids,
      mask: new Array(ids.length).fill(1),
      typeIds: new Array(ids.length).fill(0),
    };
  }
}
