// Post-process ASR transcripts before they hit the intents engine.
//
// ASR output is messy. Three fixups live here:
//   1. Spaced-letter tickers: "U S D C" -> "USDC" (when joined form is a
//      known asset in the bundle).
//   2. Phonetic confusions: "play" -> "pay". In a payments grammar, "play"
//      is almost always a mishearing — the engine otherwise lands the intent
//      on `pay` but slot extraction picks "Play" as the recipient.
//   3. Word-numbers: "ten rand" -> "10 rand", "one hundred and fifty" -> "150".
//      The slot regex only matches digits, so word-numbers return a null
//      amount from inference.

const UNITS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4,
  five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14,
  fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19,
};

const TENS = {
  twenty: 20, thirty: 30, forty: 40, fifty: 50,
  sixty: 60, seventy: 70, eighty: 80, ninety: 90,
};

const NUM_TOKENS = new Set([...Object.keys(UNITS), ...Object.keys(TENS), 'hundred', 'thousand']);

// Regex that captures maximal runs of number words (plus glue words "a"/"and")
// joined by spaces or hyphens. Covers "ten", "twenty-five", "a hundred",
// "one hundred and fifty", "two thousand five hundred".
const NUM_WORD = '(?:a|and|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)';
const NUM_PHRASE_RE = new RegExp(`\\b${NUM_WORD}(?:[-\\s]+${NUM_WORD})*\\b`, 'gi');

function parseNumberPhrase(phrase) {
  const tokens = phrase.toLowerCase().split(/[-\s]+/).filter(Boolean);
  // Require at least one real number word; "a", "and" alone don't count.
  if (!tokens.some((t) => NUM_TOKENS.has(t))) return null;

  let total = 0;
  let current = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === 'hundred') {
      current = (current || 1) * 100;
    } else if (t === 'thousand') {
      total += (current || 1) * 1000;
      current = 0;
    } else if (UNITS[t] !== undefined) {
      current += UNITS[t];
    } else if (TENS[t] !== undefined) {
      current += TENS[t];
    } else if (t === 'a') {
      // "a" only counts as 1 when it's multiplying a scale ("a hundred rand").
      const next = tokens[i + 1];
      if (next !== 'hundred' && next !== 'thousand') return null;
    } else if (t === 'and') {
      // Connector in "one hundred and fifty" — skip.
    } else {
      return null;
    }
  }
  return total + current;
}

function wordsToDigits(text) {
  return text.replace(NUM_PHRASE_RE, (phrase) => {
    const value = parseNumberPhrase(phrase);
    return value === null ? phrase : String(value);
  });
}

function fixPhonetic(text) {
  // "Play Bob R10" is almost always a mishearing of "Pay Bob R10".
  return text.replace(/\bplay\b/gi, 'pay');
}

export function makeNormalizer(bundle) {
  const assets = new Set((bundle.known_assets ?? []).map((s) => s.toUpperCase()));

  // Matches 2–6 single letters separated by spaces (and optional periods),
  // like "U S D C" or "B. T. C." — the typical ASR output for tickers.
  const spacedLettersRe = /\b([A-Za-z])(?:[.\s]+([A-Za-z])){1,5}\b/g;

  function collapseSpacedTickers(text) {
    return text.replace(spacedLettersRe, (match) => {
      const joined = match.replace(/[.\s]/g, '').toUpperCase();
      return assets.has(joined) ? joined : match;
    });
  }

  function normalize(text) {
    let out = text.trim();
    out = collapseSpacedTickers(out);
    out = fixPhonetic(out);
    out = wordsToDigits(out);
    return out;
  }

  return normalize;
}
