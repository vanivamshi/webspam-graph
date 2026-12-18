"""Coordinated-infrastructure clusters.

An attribute is *rare* when at least 2 and at most `max_share` labelled domains share it.
Popular attributes (a Cloudflare IP, a big registrar's nameservers, a web directory linking to
everything) are dropped, because sharing them says nothing about common ownership.

Two domains are linked when they share a registration burst, when they share rare current-DNS
attributes of at least two different kinds (say the same IP *and* the same nameservers: one
shared IP is common on cheap shared hosting and chains thousands of domains), or when their rare
link attributes overlap strongly: at least `min_link_shared` in common *and* a Jaccard
similarity of at least `min_link_jaccard`. Well-linked sites share some linking pages by
chance, and counting shared links alone chained most of the dataset into one component of
thousands; link-farm members share most of their links. Connected
components of the resulting domain graph are the clusters.

Attribute kinds:
  historical (safe to use for the main model)
    reg_burst  same registrar and creation time within the same hour (bulk registration)
    cocite     linked from the same page in the pre-cutoff link graph (link farms)
    links_to   links to the same rare page in the pre-cutoff link graph
  current (collected today; optimistic, see dns_infra.py)
    ip, ns, mx exact A record, nameserver set, mail server
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HISTORICAL = ("reg_burst", "cocite", "links_to")
CURRENT = ("ip", "ns", "mx")
STRONG_KINDS = ("reg_burst",)
LINK_KINDS = ("cocite", "links_to")


def attributes(labels: pd.DataFrame, rdap: dict, dns: dict, nodes: pd.DataFrame | None,
               src: np.ndarray | None, dst: np.ndarray | None) -> pd.DataFrame:
    rows = []
    for d in labels["domain"]:
        r = rdap.get(d) or {}
        if r.get("created") and r.get("registrar"):
            rows.append((d, "reg_burst", f"{r['registrar'].lower()}|{r['created'][:13]}"))
        q = dns.get(d) or {}
        for ip in q.get("A") or []:
            rows.append((d, "ip", ip))
        if q.get("NS"):
            rows.append((d, "ns", ",".join(q["NS"])))
        for mx in q.get("MX") or []:
            rows.append((d, "mx", mx))
    frames = [pd.DataFrame(rows, columns=["domain", "kind", "value"])]
    if nodes is not None and src is not None:
        vids = nodes["vid"].to_numpy(np.int64)
        dom_of = pd.Series(nodes["domain"].to_numpy(), index=vids)
        for kind, labelled_end, other_end in (("cocite", dst, src), ("links_to", src, dst)):
            m = np.isin(labelled_end, vids)
            frames.append(pd.DataFrame({"domain": dom_of.loc[labelled_end[m]].to_numpy(),
                                        "kind": kind, "value": other_end[m].astype(str)}))
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def _pairs(a: pd.DataFrame) -> pd.DataFrame:
    m = a[["domain", "attr"]].merge(a[["domain", "attr"]], on="attr")
    return m[m["domain_x"] < m["domain_y"]]


def components(labels: pd.DataFrame, attrs: pd.DataFrame, kinds, max_share: int = 25,
               min_link_shared: int = 3, min_link_jaccard: float = 0.5) -> pd.Series:
    """Component id per label row; rows with no qualifying link are singletons."""
    a = attrs[attrs["kind"].isin(kinds) & attrs["domain"].isin(set(labels["domain"]))]
    a = a.assign(attr=a["kind"] + ":" + a["value"])
    counts = a.groupby("attr")["domain"].nunique()
    a = a[a["attr"].map(counts).between(2, max_share)]
    strong = _pairs(a[a["kind"].isin(STRONG_KINDS)])[["domain_x", "domain_y"]]
    cur = a[a["kind"].isin(CURRENT)]
    cur_pairs = _pairs(cur).merge(cur[["attr", "kind"]].drop_duplicates(), on="attr")
    n_kinds = cur_pairs.groupby(["domain_x", "domain_y"])["kind"].nunique()
    edges = [strong, n_kinds[n_kinds >= 2].reset_index()[["domain_x", "domain_y"]]]
    la = a[a["kind"].isin(LINK_KINDS)]
    if not la.empty:
        n_links = la.groupby("domain").size()
        link = _pairs(la).groupby(["domain_x", "domain_y"]).size().rename("shared").reset_index()
        union = (link["domain_x"].map(n_links).to_numpy() + link["domain_y"].map(n_links).to_numpy()
                 - link["shared"].to_numpy())
        keep = (link["shared"].to_numpy() >= min_link_shared) & (link["shared"].to_numpy() / union >= min_link_jaccard)
        edges.append(link.loc[keep, ["domain_x", "domain_y"]])
    edges = pd.concat(edges, ignore_index=True)
    dom_idx = pd.Series(np.arange(len(labels)), index=labels["domain"].to_numpy())
    i, j = dom_idx[edges["domain_x"]].to_numpy(), dom_idx[edges["domain_y"]].to_numpy()
    g = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(labels), len(labels)))
    _, comp = connected_components(g, directed=False)
    return pd.Series(comp, index=labels.index)


def seeded_feature_fn(comp: pd.Series, prefix: str):
    size = comp.map(comp.value_counts())

    def fn(bad: np.ndarray, good: np.ndarray) -> pd.DataFrame:
        # Rows being assigned are never seeds (see split.out_of_fold), so no self-exclusion.
        n_bad = comp.map(pd.Series(bad, index=comp.index).groupby(comp).sum())
        n_good = comp.map(pd.Series(good, index=comp.index).groupby(comp).sum())
        return pd.DataFrame({
            f"{prefix}_log_size": np.log(size),
            f"{prefix}_bad_seeds": n_bad,
            f"{prefix}_good_seeds": n_good,
            f"{prefix}_bad_frac": n_bad / (n_bad + n_good).where(n_bad + n_good > 0),
        }, index=comp.index)

    return fn


def describe(labels: pd.DataFrame, comp: pd.Series, attrs: pd.DataFrame, kinds, top: int = 10) -> dict:
    df = labels.assign(comp=comp)
    sizes = df.groupby("comp").agg(n=("label", "size"), bad=("label", "sum"))
    multi = sizes[sizes["n"] >= 2]
    mixed = multi[(multi["bad"] > 0) & (multi["bad"] < multi["n"])]
    in_multi = df["comp"].isin(multi.index)
    biggest = multi.sort_values("bad", ascending=False).head(top)
    a = attrs[attrs["kind"].isin(kinds)]
    examples = []
    for c, row in biggest.iterrows():
        doms = df.loc[df["comp"] == c, "domain"].tolist()
        examples.append({"size": int(row["n"]), "malicious": int(row["bad"]),
                         "via": a[a["domain"].isin(doms)]["kind"].value_counts().to_dict(),
                         "sample": sorted(doms)[:6]})
    return {
        "clusters_ge2": int(len(multi)),
        "largest": int(multi["n"].max()) if len(multi) else 0,
        "domains_in_clusters": {"malicious": int((in_multi & (df["label"] == 1)).sum()),
                                "benign": int((in_multi & (df["label"] == 0)).sum())},
        "pure_malicious_clusters": int((multi["bad"] == multi["n"]).sum()),
        "pure_benign_clusters": int((multi["bad"] == 0).sum()),
        "mixed_clusters": int(len(mixed)),
        "top_malicious_clusters": examples,
    }


def guilt_by_association(labels: pd.DataFrame, feats: pd.DataFrame, prefix: str) -> dict:
    """Rule on test rows: flag if the cluster holds a train-bad domain and no train-benign one."""
    test = labels["split"] == "test"
    flag = (feats[f"{prefix}_bad_seeds"] > 0) & (feats[f"{prefix}_good_seeds"] == 0)
    y, f = labels.loc[test, "label"], flag[test]
    tp = int((f & (y == 1)).sum())
    fp = int((f & (y == 0)).sum())
    return {"flagged": int(f.sum()), "true_positive": tp, "false_positive": fp,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, int((y == 1).sum())),
            "benign_fpr": fp / max(1, int((y == 0).sum()))}


def guilt_online(labels: pd.DataFrame, comp: pd.Series) -> dict:
    """Online variant on test rows: flag a domain if a cluster-mate was reported as malicious
    *before* it (train or test), and no cluster-mate is a known-benign train domain. This is
    what a live feed allows: campaign members reported earlier vouch for later ones."""
    df = labels.assign(comp=comp)
    sizes = df["comp"].map(df["comp"].value_counts())
    flag = pd.Series(False, index=df.index)
    for _, g in df[sizes >= 2].groupby("comp"):
        bad_times = g.loc[g["label"] == 1, "ref_time"]
        known_good = ((g["split"] == "train") & (g["label"] == 0)).any()
        if known_good or bad_times.empty:
            continue
        first_bad = bad_times.min()
        flag.loc[g.index] = g["ref_time"] > first_bad
    test = df["split"] == "test"
    y, f = df.loc[test, "label"], flag[test]
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    return {"flagged": int(f.sum()), "true_positive": tp, "false_positive": fp,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, int((y == 1).sum())),
            "benign_fpr": fp / max(1, int((y == 0).sum()))}
