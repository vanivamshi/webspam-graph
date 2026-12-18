"""Domain-string features. Domain-level only: benign domains have no URLs, so URL paths
would separate the classes trivially and measure nothing."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from .util import split_domain

BRANDS = ["paypal", "apple", "icloud", "microsoft", "office", "outlook", "amazon", "netflix",
          "facebook", "instagram", "whatsapp", "google", "gmail", "chase", "wellsfargo",
          "bankofamerica", "citi", "hsbc", "santander", "allegro", "irs", "usps", "dhl", "fedex",
          "ups", "coinbase", "binance", "metamask", "ledger", "steam", "roblox", "adobe", "dropbox",
          "docusign", "linkedin", "att", "verizon", "comcast", "xfinity", "optus", "telstra", "ebay",
          "walmart", "rakuten", "aeon", "mufg", "smbc", "yahoo", "spotify", "disney", "booking"]
KEYWORDS = ["login", "signin", "secure", "verify", "account", "update", "support", "wallet", "bank",
            "confirm", "service", "billing", "auth", "recovery", "unlock", "help", "client", "online",
            "pay", "claim", "refund", "track", "delivery", "parcel", "reward", "bonus", "gift"]
VOWELS = set("aeiou")
LEXICAL_CATEGORICAL = ["tld"]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _longest_run(s: str, chars: set) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if ch in chars else 0
        best = max(best, cur)
    return best


def _brand_hit(sld: str) -> int:
    tokens = [t for t in re.split(r"[-\d]+", sld) if t]
    for b in BRANDS:
        if sld == b:
            return 0  # the brand's own domain
        for t in tokens:
            if t == b or (len(b) >= 5 and b in t):
                return 1
    return 0


def lexical_features(domains: pd.Series, top_slds: list[str]) -> pd.DataFrame:
    parts = [split_domain(d) for d in domains]
    slds = [p[0] for p in parts]
    consonants = set("bcdfghjklmnpqrstvwxyz")
    rows = []
    for d, (sld, suffix) in zip(domains, parts):
        letters = [c for c in sld if c.isalpha()]
        rows.append({
            "lex_len": len(d),
            "lex_sld_len": len(sld),
            "lex_suffix_labels": suffix.count(".") + 1,
            "lex_digits": sum(c.isdigit() for c in sld),
            "lex_digit_ratio": sum(c.isdigit() for c in sld) / max(1, len(sld)),
            "lex_hyphens": sld.count("-"),
            "lex_entropy": _entropy(sld),
            "lex_vowel_ratio": sum(c in VOWELS for c in letters) / max(1, len(letters)),
            "lex_consonant_run": _longest_run(sld, consonants),
            "lex_punycode": int("xn--" in d),
            "lex_brand": _brand_hit(sld),
            "lex_keywords": sum(k in sld for k in KEYWORDS),
            "tld": suffix,
        })
    out = pd.DataFrame(rows, index=domains.index)
    # Typosquatting: edit distance to the nearest *different* popular second-level name.
    top = list(dict.fromkeys(top_slds))
    if top and slds:
        dist = cdist(slds, top, scorer=Levenshtein.distance, workers=-1).astype(float)
        dist[dist == 0] = np.inf
        nearest = dist.min(axis=1)
        out["lex_min_edit_top"] = np.where(np.isinf(nearest), np.nan, nearest)
        out["lex_lookalike"] = ((nearest <= 2) & (np.array([len(s) for s in slds]) >= 5)).astype(int)
    return out
