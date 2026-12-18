"""Labelled domains: PhishTank (malicious, dated) vs a Tranco sample (benign).

Unit of analysis is the registered domain (eTLD+1). Choices that matter:
  * a malicious domain's reference time is its first PhishTank submission;
  * malicious domains inside the Tranco top `pop_exclude` are dropped: they are hosting
    platforms or compromised legitimate sites, not attacker-registered domains;
  * benign domains are sampled uniformly from the Tranco top 1M (mostly long tail) and get
    reference times drawn from the malicious distribution, so both classes span the
    train/test cutoff in the same proportion and time-dependent features are comparable.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CUTOFF, DATA, SEED
from .util import download, host_of, registered_domain

PHISHTANK_URL = "https://data.phishtank.com/data/online-valid.csv"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"


def fetch_raw(refresh: bool = False):
    raw = DATA / "raw"
    paths = {}
    for name, url in (("phishtank.csv", PHISHTANK_URL), ("tranco.csv.zip", TRANCO_URL)):
        p = raw / name
        if refresh or not p.exists():
            download(url, p)
        paths[name] = p
    return paths["phishtank.csv"], paths["tranco.csv.zip"]


def load_tranco(path) -> pd.DataFrame:
    tr = pd.read_csv(path, names=["rank", "entry"], compression="zip")
    tr["domain"] = tr["entry"].map(registered_domain)
    return tr.dropna(subset=["domain"]).drop_duplicates("domain")[["rank", "domain"]]


def malicious_from_phishtank(pt: pd.DataFrame) -> pd.DataFrame:
    pt = pt.copy()
    pt["domain"] = pt["url"].map(host_of).map(registered_domain)
    pt["t"] = pd.to_datetime(pt["submission_time"], utc=True, errors="coerce")
    pt = pt.dropna(subset=["domain", "t"]).sort_values("t")
    return pt.groupby("domain", as_index=False).agg(
        ref_time=("t", "first"), target=("target", "first"), n_urls=("url", "size"))


def build_labels(tranco: pd.DataFrame, bad: pd.DataFrame, n_benign: int, cutoff: str = CUTOFF,
                 pop_exclude: int = 100_000, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    popular = set(tranco.loc[tranco["rank"] <= pop_exclude, "domain"])
    all_bad = set(bad["domain"])
    n_popular = int(bad["domain"].isin(popular).sum())
    bad = bad[~bad["domain"].isin(popular)]

    cand = tranco[~tranco["domain"].isin(all_bad)]
    ben = cand.sample(n=min(n_benign, len(cand)), random_state=seed)
    rng = np.random.default_rng(seed)
    ben_times = rng.choice(bad["ref_time"].to_numpy(), size=len(ben), replace=True)

    labels = pd.concat([
        pd.DataFrame({"domain": bad["domain"], "label": 1, "ref_time": bad["ref_time"],
                      "source": "phishtank", "target": bad["target"]}),
        pd.DataFrame({"domain": ben["domain"], "label": 0, "ref_time": pd.to_datetime(ben_times, utc=True),
                      "source": "tranco", "target": None}),
    ], ignore_index=True)
    labels["split"] = np.where(labels["ref_time"] < pd.Timestamp(cutoff, tz="UTC"), "train", "test")
    labels = labels.sort_values(["ref_time", "domain"]).reset_index(drop=True)

    stats = {
        "cutoff": cutoff,
        "malicious_dropped_as_popular": n_popular,
        "counts": labels.groupby(["split", "label"]).size().rename("n").reset_index().to_dict("records"),
    }
    return labels, stats


def run(n_benign: int = 10_000, cutoff: str = CUTOFF, refresh: bool = False) -> pd.DataFrame:
    pt_path, tr_path = fetch_raw(refresh)
    pt = pd.read_csv(pt_path, usecols=["url", "submission_time", "target"])
    labels, stats = build_labels(load_tranco(tr_path), malicious_from_phishtank(pt), n_benign, cutoff)
    labels.to_parquet(DATA / "labels.parquet", index=False)
    (DATA / "labels_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    return labels
