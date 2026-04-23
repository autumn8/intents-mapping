// Slot extractors — 1:1 TS port of src/intents/slots.py.
// All patterns, stopwords, and known_assets come from bundle.json.

type Bundle = {
  slot_patterns: Record<string, string>;
  stopwords: { pay: string[]; swap: string[]; possessive: string[] };
  known_assets: string[];
};

export type Amount = { value: number; currency: string | null };
export type Slots = Record<string, unknown>;

export function makeSlotExtractor(bundle: Bundle) {
  const PAY_STOP  = new Set(bundle.stopwords.pay);
  const SWAP_STOP = new Set(bundle.stopwords.swap);
  const POSS_STOP = new Set(bundle.stopwords.possessive);
  const ASSETS    = new Set(bundle.known_assets);
  const P = bundle.slot_patterns;

  const titlecase = (s: string) =>
    s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s;

  const parseAmount = (text: string): Amount | null => {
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
  };

  const stripAmounts = (text: string): string =>
    text
      .replace(new RegExp(P.amount_prefix, 'gi'), ' ')
      .replace(new RegExp(P.amount_suffix, 'gi'), ' ')
      .replace(new RegExp(P.bare_number, 'g'), ' ');

  const extractAsset = (text: string): string | null => {
    for (const pat of [P.asset_worth, P.asset_in]) {
      const m = new RegExp(pat, 'i').exec(text);
      if (m && ASSETS.has(m[1].toUpperCase())) return m[1].toUpperCase();
    }
    for (const m of text.matchAll(new RegExp(P.asset_token, 'g'))) {
      const t = m[1].toUpperCase();
      if (ASSETS.has(t)) return t;
    }
    return null;
  };

  const extractPay = (text: string): Slots => {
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
  };

  const extractSwap = (text: string): Slots => {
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
  };

  const extractGetAddress = (text: string): Slots => {
    for (const m of text.matchAll(new RegExp(P.possessive, 'g'))) {
      if (!POSS_STOP.has(m[1].toLowerCase())) return { name: titlecase(m[1]) };
    }
    const of = new RegExp(P.of_for, 'i').exec(text);
    if (of) return { name: titlecase(of[1]) };
    return { name: null };
  };

  return function extractSlots(intent: string, text: string): Slots {
    switch (intent) {
      case 'pay':         return extractPay(text);
      case 'swap':        return extractSwap(text);
      case 'get_address': return extractGetAddress(text);
      default:            return {};
    }
  };
}
