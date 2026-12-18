"""Current DNS state: A/NS/MX records and the origin ASN of the first IP (Team Cymru).

Collected today, not at report time, so it is optimistic: a domain that was taken down
since it was reported may no longer resolve, or may point at a registrar's suspension
host. It is kept in a separate feature family and reported apart from the main model.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import dns.exception
import dns.resolver
import numpy as np
import pandas as pd

from .config import DATA
from .util import JsonlCache, registered_domain

DNS_CATEGORICAL = ["dns_asn", "dns_ns_provider"]


def _resolver() -> dns.resolver.Resolver:
    r = dns.resolver.Resolver()
    r.timeout, r.lifetime = 3, 6
    return r


def lookup(domain: str) -> dict:
    r = _resolver()
    out: dict = {"A": [], "NS": [], "MX": [], "nxdomain": False, "asn": None}
    for rtype in ("A", "NS", "MX"):
        try:
            ans = r.resolve(domain, rtype)
        except dns.resolver.NXDOMAIN:
            out["nxdomain"] = True
            return out
        except (dns.resolver.NoAnswer, dns.resolver.NoNameservers, dns.exception.Timeout,
                dns.name.EmptyLabel, dns.name.LabelTooLong):
            continue
        if rtype == "MX":
            out["MX"] = sorted(str(x.exchange).rstrip(".").lower() for x in ans)
        else:
            out[rtype] = sorted(str(x).rstrip(".").lower() for x in ans)
    if out["A"]:
        q = ".".join(reversed(out["A"][0].split("."))) + ".origin.asn.cymru.com"
        try:
            txt = str(r.resolve(q, "TXT")[0]).strip('"')
            out["asn"] = txt.split("|")[0].split()[0]
        except Exception:
            pass
    return out


def fetch(domains: list[str], workers: int = 32) -> JsonlCache:
    cache = JsonlCache(DATA / "dns.jsonl")
    todo = [d for d in domains if d not in cache]

    def one(d):
        cache.put(d, lookup(d))

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 2000 == 0:
                print(f"dns {i}/{len(todo)}", flush=True)
    print(f"dns done: {len(todo)} queried")
    return cache


def dns_features(labels: pd.DataFrame, records: dict[str, dict]) -> pd.DataFrame:
    rec = labels["domain"].map(lambda d: records.get(d) or {})
    ns = rec.map(lambda r: r.get("NS") or [])
    return pd.DataFrame({
        "dns_resolves": rec.map(lambda r: int(bool(r.get("A")))),
        "dns_nxdomain": rec.map(lambda r: int(bool(r.get("nxdomain")))),
        "dns_n_a": rec.map(lambda r: len(r.get("A") or [])),
        "dns_has_mx": rec.map(lambda r: int(bool(r.get("MX")))),
        "dns_n_ns": ns.map(len),
        "dns_asn": rec.map(lambda r: r.get("asn")),
        "dns_ns_provider": ns.map(lambda xs: registered_domain(xs[0]) if xs else None),
    }, index=labels.index).astype({"dns_n_a": np.int64})
