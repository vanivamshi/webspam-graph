"""Registration data from RDAP, queried at each TLD registry via the IANA bootstrap file.

Only historical fields are turned into features: the creation date and the registrar.
Current-state fields (status, nameservers, expiry, last-changed) move when a domain is
taken down or renewed, which would leak the label, so they are not used.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from .config import DATA
from .util import JsonlCache, session

BOOTSTRAP = "https://data.iana.org/rdap/dns.json"
REGISTRATION_CATEGORICAL = ["registrar"]


def bootstrap(sess) -> dict[str, str]:
    j = sess.get(BOOTSTRAP, timeout=60).json()
    out = {}
    for tlds, urls in j["services"]:
        url = next((u for u in urls if u.startswith("https")), urls[0])
        for t in tlds:
            out[t.lower()] = url if url.endswith("/") else url + "/"
    return out


def _vcard_fn(entity: dict) -> str | None:
    try:
        for item in entity["vcardArray"][1]:
            if item[0] == "fn":
                return item[3]
    except (KeyError, IndexError, TypeError):
        pass
    return None


def parse_rdap(j: dict) -> dict:
    events = {e.get("eventAction"): e.get("eventDate") for e in j.get("events", [])}
    registrar = None
    for ent in j.get("entities", []):
        if "registrar" in ent.get("roles", []):
            registrar = _vcard_fn(ent) or ent.get("handle")
    ns = sorted(n["ldhName"].lower().rstrip(".") for n in j.get("nameservers", []) if n.get("ldhName"))
    return {"created": events.get("registration"), "registrar": registrar, "nameservers": ns}


def fetch(domains: list[str], per_host: int = 4) -> JsonlCache:
    """One small thread pool per registry, so a registry that throttles us only slows itself."""
    cache = JsonlCache(DATA / "rdap.jsonl")
    # 429s are handled below with a capped wait, not by the HTTP retry layer.
    sess = session(retries=3, retry_statuses=(500, 502, 503, 504))
    boot = bootstrap(sess)
    todo = [d for d in domains if d not in cache]

    def one(domain: str):
        base = boot.get(domain.rsplit(".", 1)[-1])
        if base is None:
            cache.put(domain, {"http": None, "error": "no_rdap_server"})
            return
        for attempt in range(4):
            try:
                r = sess.get(base + "domain/" + domain, timeout=(10, 30),
                             headers={"Accept": "application/rdap+json"})
            except Exception as e:  # network errors are not cached, so a rerun retries them
                return f"{domain}: {type(e).__name__}"
            if r.status_code != 429:
                break
            time.sleep(min(60, 5 * 2 ** attempt))
        if r.status_code == 200:
            try:
                cache.put(domain, {"http": 200, **parse_rdap(r.json())})
            except ValueError:
                return f"{domain}: bad json"
        elif r.status_code == 404:
            cache.put(domain, {"http": 404})
        else:
            return f"{domain}: HTTP {r.status_code}"

    by_host: dict[str, list[str]] = {}
    for d in todo:
        base = boot.get(d.rsplit(".", 1)[-1])
        by_host.setdefault(urlsplit(base).netloc if base else "", []).append(d)
    pools = {h: ThreadPoolExecutor(1 if h == "" else per_host) for h in by_host}
    futures = [pools[h].submit(one, d) for h, ds in by_host.items() for d in ds]
    errors = []
    for i, fut in enumerate(as_completed(futures), 1):
        if err := fut.result():
            errors.append(err)
        if i % 1000 == 0:
            print(f"rdap {i}/{len(todo)} ({len(errors)} transient errors)", flush=True)
    for pool in pools.values():
        pool.shutdown()
    print(f"rdap done: {len(todo)} queried over {len(by_host)} registries, "
          f"{len(errors)} transient errors (rerun to retry)")
    if errors:
        print("  e.g. " + "; ".join(errors[:5]))
    return cache


def _norm_registrar(name) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    name = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    name = re.sub(r"\b(inc|llc|ltd|limited|corp|corporation|co|gmbh|sa|ag|bv|srl)\b", " ", name)
    return " ".join(name.split()) or None


def registration_features(labels: pd.DataFrame, records: dict[str, dict]) -> pd.DataFrame:
    rec = labels["domain"].map(lambda d: records.get(d) or {})
    created = pd.to_datetime(rec.map(lambda r: r.get("created")), utc=True, errors="coerce", format="ISO8601")
    age = (labels["ref_time"] - created).dt.total_seconds() / 86400
    # A creation date after the report means the domain was dropped and re-registered since,
    # so neither field describes the domain as it was when reported.
    stale = age < 0
    age = age.mask(stale)
    registrar = rec.map(lambda r: _norm_registrar(r.get("registrar"))).mask(stale)
    return pd.DataFrame({"reg_log_age_days": np.log1p(age), "registrar": registrar}, index=labels.index)
