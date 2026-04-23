"""Per-intent slot extractors. Regex-first, deterministic, fast."""

from __future__ import annotations

import re
from typing import Callable

AMOUNT_PREFIX_RE = re.compile(
    r"(?<![A-Za-z])(R|\$)\s*(\d+(?:\.\d+)?)", re.IGNORECASE
)
AMOUNT_SUFFIX_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(rand|zar|dollars?|usd|bucks)\b", re.IGNORECASE
)
BARE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

SUFFIX_CURRENCY = {
    "rand": "ZAR", "zar": "ZAR",
    "dollar": "USD", "dollars": "USD", "usd": "USD", "bucks": "USD",
}


def parse_amount(text: str) -> dict | None:
    """Return {value, currency} or None. currency is None for bare numbers."""
    m = AMOUNT_PREFIX_RE.search(text)
    if m:
        sign = m.group(1)
        currency = "ZAR" if sign.lower() == "r" else "USD"
        return {"value": float(m.group(2)), "currency": currency}
    m = AMOUNT_SUFFIX_RE.search(text)
    if m:
        return {
            "value": float(m.group(1)),
            "currency": SUFFIX_CURRENCY[m.group(2).lower()],
        }
    m = BARE_NUMBER_RE.search(text)
    if m:
        return {"value": float(m.group(0)), "currency": None}
    return None


def _strip_amounts(text: str) -> str:
    cleaned = AMOUNT_PREFIX_RE.sub(" ", text)
    cleaned = AMOUNT_SUFFIX_RE.sub(" ", cleaned)
    cleaned = BARE_NUMBER_RE.sub(" ", cleaned)
    return cleaned


def _titlecase(name: str) -> str:
    return name[:1].upper() + name[1:].lower() if name else name


PAY_STOPWORDS = {
    "pay", "send", "transfer", "wire", "give", "shoot", "drop", "forward",
    "yeet", "swing", "zap", "flick", "ping", "sling", "chuck", "toss", "bump",
    "to", "for", "the", "a", "an", "please", "and",
    "i", "you", "can", "want", "me",
    "worth", "of", "in",
}

# Known crypto ticker symbols. Used to detect the asset a pay is denominated
# in ("R10 worth of USDC", "Send Bob 5 ETH", "Transfer 100 USDT to Dave")
# and to stop them leaking into the recipient slot.
KNOWN_ASSETS: set[str] = {
    "BTC", "ETH", "USDC", "USDT", "DAI", "SOL", "MATIC", "AVAX", "LINK",
    "DOT", "ADA", "XRP", "LTC", "BNB", "TRX", "ATOM", "NEAR", "ARB", "OP",
    "UNI", "AAVE", "SHIB", "DOGE", "PEPE",
}

ASSET_WORTH_RE = re.compile(r"\bworth\s+of\s+([A-Za-z]{2,6})\b", re.IGNORECASE)
ASSET_IN_RE = re.compile(r"\bin\s+([A-Za-z]{2,6})\b", re.IGNORECASE)
# Match at word boundary OR directly after a digit — so "USDC" in "20USDC" is
# picked up as an asset even when no space separates amount and ticker.
ASSET_TOKEN_RE = re.compile(r"(?:\b|(?<=\d))([A-Za-z]{2,6})\b")


def _extract_asset(text: str) -> str | None:
    # Prefer explicit "worth of X" / "in X" forms — they're unambiguous.
    for pat in (ASSET_WORTH_RE, ASSET_IN_RE):
        m = pat.search(text)
        if m and m.group(1).upper() in KNOWN_ASSETS:
            return m.group(1).upper()
    # Otherwise take any known ticker that appears.
    for m in ASSET_TOKEN_RE.finditer(text):
        tok = m.group(1).upper()
        if tok in KNOWN_ASSETS:
            return tok
    return None


def extract_pay(text: str) -> dict:
    amount = parse_amount(text)
    asset = _extract_asset(text)
    cleaned = _strip_amounts(text)
    tokens = re.findall(r"[A-Za-z]+", cleaned)
    recipient = None
    for t in tokens:
        if t.lower() in PAY_STOPWORDS:
            continue
        if t.upper() in KNOWN_ASSETS:
            continue
        recipient = _titlecase(t)
        break
    return {"recipient": recipient, "amount": amount, "asset": asset}


SWAP_STOPWORDS = {
    "swap", "exchange", "convert", "trade", "change", "turn", "flip",
    "buy", "purchase",
    "for", "to", "into", "with", "using", "from",
    "worth", "of", "the", "a", "an", "please",
    "i", "want", "some",
}

# Connectors whose presence inverts source/destination:
# "Buy 20 BTC {with,using,from} USDC" → amount refers to destination (BTC),
# source is USDC (right of connector), destination is BTC (left of connector).
INVERSE_SWAP_CONNECTORS = {"with", "using", "from"}


def extract_swap(text: str) -> dict:
    amount = parse_amount(text)
    cleaned = _strip_amounts(text)

    # Pick the earliest of "for"/"into"/"with"/"using"/"from" in ORIGINAL text,
    # so positions line up with the amount position for amount_side detection.
    # "with"/"using"/"from" flip which side is source. Fall back to the LAST "to"
    # — avoids splitting on infinitive "to" in phrases like "want to swap X for Y".
    candidates = []
    for conn in ("for", "into", "with", "using", "from"):
        m = re.search(rf"\b{conn}\b", text, re.IGNORECASE)
        if m:
            candidates.append((m.start(), m.end(), conn))
    conn_token: str | None = None
    conn_start = -1
    if candidates:
        candidates.sort()
        conn_start, _, conn_token = candidates[0]
    else:
        to_matches = list(re.finditer(r"\bto\b", text, re.IGNORECASE))
        if to_matches:
            conn_start = to_matches[-1].start()
            conn_token = "to"

    left_is_source = conn_token not in INVERSE_SWAP_CONNECTORS

    # Amount position in original text — mirrors parse_amount's precedence.
    amount_pos = -1
    for pat in (AMOUNT_PREFIX_RE, AMOUNT_SUFFIX_RE, BARE_NUMBER_RE):
        m = pat.search(text)
        if m:
            amount_pos = m.start()
            break

    if amount is None:
        amount_side = None
    elif conn_start < 0:
        amount_side = "source"
    else:
        amount_on_left = amount_pos < conn_start
        amount_side = "source" if amount_on_left == left_is_source else "destination"

    # Split cleaned on the chosen connector for token extraction.
    if conn_token:
        m = re.search(rf"\b{conn_token}\b", cleaned, re.IGNORECASE)
        left, right = (cleaned[: m.start()], cleaned[m.end() :]) if m else (cleaned, "")
    else:
        left, right = cleaned, ""

    def first_token(s: str) -> str | None:
        for tok in re.findall(r"[A-Za-z]{2,10}", s):
            if tok.lower() not in SWAP_STOPWORDS:
                return tok.upper()
        return None

    left_tok, right_tok = first_token(left), first_token(right)
    from_token, to_token = (left_tok, right_tok) if left_is_source else (right_tok, left_tok)

    return {
        "amount": amount,
        "from_token": from_token,
        "to_token": to_token,
        "amount_side": amount_side,
    }


POSSESSIVE_STOPWORDS = {"what", "that", "it", "he", "she", "whose", "who", "there"}
POSSESSIVE_RE = re.compile(r"\b([A-Za-z]+)['’]s\b")
OF_FOR_RE = re.compile(r"\b(?:of|for)\s+([A-Za-z]+)", re.IGNORECASE)


def extract_get_address(text: str) -> dict:
    for m in POSSESSIVE_RE.finditer(text):
        candidate = m.group(1)
        if candidate.lower() not in POSSESSIVE_STOPWORDS:
            return {"name": _titlecase(candidate)}
    m = OF_FOR_RE.search(text)
    if m:
        return {"name": _titlecase(m.group(1))}
    return {"name": None}


EXTRACTORS: dict[str, Callable[[str], dict]] = {
    "pay": extract_pay,
    "swap": extract_swap,
    "get_address": extract_get_address,
}


def extract_slots(intent: str, text: str) -> dict:
    fn = EXTRACTORS.get(intent)
    return fn(text) if fn else {}
