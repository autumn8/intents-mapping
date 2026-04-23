"""Intent registry: labels → exemplar phrases used as embedding anchors.

Exemplars are the only way the engine knows what each intent "sounds like".
More varied phrasings = more robust matching. Aim for:
  - different verbs ("pay" / "send" / "wire" / "shoot")
  - different word orders ("R10 to Bob" vs "Bob R10")
  - polite vs terse ("can you pay Bob R10" vs "Pay Bob R10")
  - different amount/currency placements
Duplicates and near-duplicates are fine — max-pooling picks the best match.
"""

from __future__ import annotations

INTENTS: dict[str, list[str]] = {
    "pay": [
        "Pay Bob R10",
        "send Alice $20",
        "transfer 50 rand to Mike",
        "send R100 to Sarah",
        "pay 5 dollars to John",
        "wire 200 to Dave",
        "send 10 bucks to Mike",
        "pay R50 to Alice",
        "transfer $100 to John",
        "shoot Bob R20",
        "give Mike 30 rand",
        "I want to pay Sarah R25",
        "can you send Alice $15",
        "forward 40 dollars to Dave",
        "drop R5 to Bob",
        "please pay John 10 rand",
        "Send mom R10 worth of USDC",
        "pay Alice $20 in USDC",
        "send Bob 5 ETH",
        "transfer 100 USDT to Dave",
        "send $50 worth of BTC to Sarah",
        "yeet Bob R10",
        "swing Alice $20",
        "zap R50 to Mike",
        "ping Sarah 10 bucks",
    ],
    "swap": [
        "Swap R1 worth of USDC for btc",
        "exchange 10 USDC to ETH",
        "convert 0.5 BTC into USDT",
        "trade 100 USDC for SOL",
        "swap 50 rand of ETH to BTC",
        "change 10 USDC for ETH",
        "turn 5 USDT into SOL",
        "I want to swap USDC for BTC",
        "trade ETH for USDC",
        "swap 25 USDC to SOL",
        "convert $100 worth of ETH to USDC",
        "exchange some ETH for BTC",
        "flip 10 USDC into ETH",
        "swap BTC for USDT",
        "buy 20 BTC with USDC",
        "purchase 0.5 ETH with USDT",
        "buy 100 SOL using USDC",
        "purchase 5 ETH from USDT",
    ],
    "get_address": [
        "Get Bob's address",
        "what's Alice's wallet",
        "address for Mike",
        "show me Dave's wallet address",
        "what is the address of Sarah",
        "lookup John's address",
        "find Bob's wallet",
        "show me the wallet address for Mike",
        "I need Alice's address",
        "pull up Sarah's wallet",
        "what is Dave's wallet address",
        "Bob's wallet please",
        "can you get John's address",
        "share Mike's address with me",
        "who is the address for Alice",
        "give me Bob's wallet",
    ],
}

LABELS: list[str] = sorted(INTENTS.keys())
