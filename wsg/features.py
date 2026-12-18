"""Assemble every feature family into one table (data/features.parquet)."""
from __future__ import annotations

import json

import pandas as pd

from . import cluster, graph
from .config import DATA, RESULTS
from .dns_infra import DNS_CATEGORICAL, dns_features
from .labels import load_tranco
from .lexical import LEXICAL_CATEGORICAL, lexical_features
from .rdap import REGISTRATION_CATEGORICAL, registration_features
from .split import assign_folds, out_of_fold
from .util import JsonlCache, split_domain

CATEGORICAL = LEXICAL_CATEGORICAL + REGISTRATION_CATEGORICAL + DNS_CATEGORICAL
PREFIXES = {"lexical": ("lex_", "tld"), "registration": ("reg_", "registrar"), "graph": ("graph_",),
            "cluster": ("clh_",), "current_dns": ("dns_", "clall_")}


def families(columns) -> dict[str, list[str]]:
    return {fam: [c for c in columns if c.startswith(pre)] for fam, pre in PREFIXES.items()}


def top_slds(n: int = 1000) -> list[str]:
    tr = load_tranco(DATA / "raw" / "tranco.csv.zip")
    return [split_domain(d)[0] for d in tr.nsmallest(n, "rank")["domain"]]


def build() -> pd.DataFrame:
    labels = pd.read_parquet(DATA / "labels.parquet")
    folds = assign_folds(labels)
    rdap = JsonlCache(DATA / "rdap.jsonl").data
    dns = JsonlCache(DATA / "dns.jsonl").data
    parts = [lexical_features(labels["domain"], top_slds()),
             registration_features(labels, rdap),
             dns_features(labels, dns)]

    nodes = src = dst = None
    if (DATA / "graph" / "nodes.parquet").exists():
        nodes, src, dst = graph.load()
        parts.append(graph.label_free_features(labels, nodes))
        parts.append(out_of_fold(labels, folds, graph.seeded_feature_fn(labels, nodes, src, dst)))
    else:
        print("no graph data: skipping graph features (run `python -m wsg graph`)")

    attrs = cluster.attributes(labels, rdap, dns, nodes, src, dst)
    stats = {}
    for prefix, kinds in (("clh", cluster.HISTORICAL), ("clall", cluster.HISTORICAL + cluster.CURRENT)):
        comp = cluster.components(labels, attrs, kinds)
        feats = out_of_fold(labels, folds, cluster.seeded_feature_fn(comp, prefix))
        parts.append(feats)
        stats[prefix] = {"kinds": list(kinds), **cluster.describe(labels, comp, attrs, kinds),
                         "guilt_by_association_test": cluster.guilt_by_association(labels, feats, prefix),
                         "guilt_online_test": cluster.guilt_online(labels, comp)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "clusters.json").write_text(json.dumps(stats, indent=2))

    X = pd.concat(parts, axis=1)
    out = pd.concat([labels, folds.rename("fold"), X], axis=1)
    out.to_parquet(DATA / "features.parquet", index=False)
    print(f"features: {len(out)} rows, {X.shape[1]} columns; "
          + ", ".join(f"{k}={len(v)}" for k, v in families(X.columns).items()))
    return out
