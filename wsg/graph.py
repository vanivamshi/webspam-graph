"""Link-graph signals from the Common Crawl domain-level web graph.

The graph files (about 11 GB compressed) are streamed, never stored. Three passes:
  1. vertices: find the graph ids of the labelled domains;
  2. edges: keep every edge with a labelled endpoint (exact degrees and reciprocity),
     then cap each labelled node at `cap` sampled edges per direction for propagation;
  3. ranks: harmonic centrality and PageRank of the labelled domains.

Features come in two kinds:
  * label-free: in the graph at all, degrees, reciprocity, hosts, centrality, PageRank;
  * label-seeded (computed out of fold, see split.py): TrustRank from benign seeds,
    anti-TrustRank from malicious seeds, and the number of known-bad direct neighbours.
Propagation runs on the 1-hop neighbourhood of the labelled set, so it captures direct
links and co-citation (two labelled domains linked from the same page), which is the
signature of link farms, not full-web TrustRank.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import CC_GRAPH_BASE, DATA, GRAPH_RELEASE, UA


def release_urls(release: str = GRAPH_RELEASE, base: str = CC_GRAPH_BASE) -> dict[str, str]:
    prefix = f"{base}/{release}/domain/{release}-domain"
    return {k: f"{prefix}-{k}.txt.gz" for k in ("vertices", "edges", "ranks")}


def rev(domain: str) -> str:
    return ".".join(reversed(domain.split(".")))


@contextmanager
def stream_gz(url: str):
    """Yield the decompressed byte stream of a remote (or file://) .gz file."""
    curl = subprocess.Popen(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "-A", UA, url],
                            stdout=subprocess.PIPE)
    dec = subprocess.Popen([shutil.which("pigz") or "gzip", "-dc"], stdin=curl.stdout,
                           stdout=subprocess.PIPE, bufsize=1 << 20)
    curl.stdout.close()
    try:
        yield dec.stdout
    except BaseException:
        dec.kill()
        curl.kill()
        raise
    dec.stdout.close()
    rc_dec, rc_curl = dec.wait(), curl.wait()
    if rc_dec or rc_curl:
        raise RuntimeError(f"stream failed (curl={rc_curl}, gunzip={rc_dec}): {url}")


def find_vertices(url: str, wanted_rev: set[str], chunk: int = 5_000_000) -> tuple[pd.DataFrame, int]:
    hits, n = [], 0
    with stream_gz(url) as f:
        for ch in pd.read_csv(f, sep="\t", header=None, names=["vid", "rev", "n_hosts"], quoting=3,
                              dtype={"vid": np.int64, "rev": str, "n_hosts": np.int64},
                              na_filter=False, chunksize=chunk):
            n = max(n, int(ch["vid"].max()) + 1)
            hits.append(ch[ch["rev"].isin(wanted_rev)])
            print(f"  vertices read: {n:,}", flush=True)
    return pd.concat(hits, ignore_index=True), n


def collect_edges(url: str, vids: np.ndarray, n_vertices: int, chunk: int = 20_000_000):
    mark = np.zeros(n_vertices, dtype=bool)
    mark[vids] = True
    src, dst, seen = [], [], 0
    with stream_gz(url) as f:
        for ch in pd.read_csv(f, sep="\t", header=None, names=["s", "d"], dtype=np.int64, chunksize=chunk):
            s, d = ch["s"].to_numpy(), ch["d"].to_numpy()
            keep = mark[s] | mark[d]
            src.append(s[keep])
            dst.append(d[keep])
            seen += len(ch)
            if seen % 200_000_000 < chunk:
                print(f"  edges read: {seen:,}", flush=True)
    return np.concatenate(src), np.concatenate(dst), seen


def find_ranks(url: str, wanted_rev: set[str], chunk: int = 5_000_000) -> pd.DataFrame:
    cols = ["hc_pos", "hc_val", "pr_pos", "pr_val", "rev", "n_hosts_r"]
    hits = []
    with stream_gz(url) as f:
        for ch in pd.read_csv(f, sep="\t", header=None, names=cols, skiprows=1, quoting=3,
                              na_filter=False, dtype={"rev": str}, chunksize=chunk):
            hits.append(ch[ch["rev"].isin(wanted_rev)])
    return pd.concat(hits, ignore_index=True)[["rev", "hc_pos", "hc_val", "pr_pos", "pr_val"]]


def cap_edges(src: np.ndarray, dst: np.ndarray, labelled: np.ndarray, cap: int, seed: int = 0):
    """Keep at most `cap` random in-edges and out-edges per labelled node."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(src))
    s, d = src[order], dst[order]
    keep = np.zeros(len(s), dtype=bool)
    for node, other_mark in ((d, labelled[d]), (s, labelled[s])):
        idx = np.flatnonzero(other_mark)
        rank = pd.Series(node[idx]).groupby(node[idx]).cumcount().to_numpy()
        keep[idx[rank < cap]] = True
    return s[keep], d[keep]


def build(labels: pd.DataFrame, release: str = GRAPH_RELEASE, base: str = CC_GRAPH_BASE,
          out: Path | None = None, cap: int = 2000) -> None:
    out = out or DATA / "graph"
    out.mkdir(parents=True, exist_ok=True)
    urls = release_urls(release, base)
    wanted = {rev(d): d for d in labels["domain"]}

    print("graph pass 1/3: vertices", flush=True)
    vt, n_vertices = find_vertices(urls["vertices"], set(wanted))
    vt["domain"] = vt["rev"].map(wanted)

    print("graph pass 2/3: edges", flush=True)
    vids = vt["vid"].to_numpy()
    src, dst, n_edges = collect_edges(urls["edges"], vids, n_vertices)
    labelled = np.zeros(n_vertices, dtype=bool)
    labelled[vids] = True
    in_deg = pd.Series(dst[labelled[dst]]).value_counts()
    out_deg = pd.Series(src[labelled[src]]).value_counts()
    keys = src * n_vertices + dst
    recip = np.isin(keys, dst * n_vertices + src)
    recip_out = pd.Series(src[recip & labelled[src]]).value_counts()
    vt["in_deg"] = vt["vid"].map(in_deg).fillna(0).astype(np.int64)
    vt["out_deg"] = vt["vid"].map(out_deg).fillna(0).astype(np.int64)
    vt["recip"] = vt["vid"].map(recip_out).fillna(0).astype(np.int64)
    s_cap, d_cap = cap_edges(src, dst, labelled, cap)
    np.savez_compressed(out / "edges.npz", src=s_cap, dst=d_cap)

    print("graph pass 3/3: ranks", flush=True)
    ranks = find_ranks(urls["ranks"], set(wanted))
    vt = vt.merge(ranks, on="rev", how="left")
    vt.drop(columns=["rev"]).to_parquet(out / "nodes.parquet", index=False)
    meta = {"release": release, "n_vertices": n_vertices, "n_edges": n_edges,
            "labelled_in_graph": len(vt), "edges_touching_labelled": int(len(src)),
            "edges_kept_after_cap": int(len(s_cap)), "cap": cap}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def ppr(adj: sp.csr_matrix, seeds: np.ndarray, alpha: float = 0.85, iters: int = 30,
        reverse: bool = False) -> np.ndarray:
    """Personalised PageRank on adj (row = source). reverse=True propagates against links,
    as in anti-TrustRank: distrust flows from a bad page to the pages that link to it."""
    n = adj.shape[0]
    if len(seeds) == 0:
        return np.zeros(n)
    m = adj.T.tocsr() if reverse else adj
    out_deg = np.asarray(m.sum(axis=1)).ravel()
    inv = np.divide(1.0, out_deg, out=np.zeros(n), where=out_deg > 0)
    p = np.zeros(n)
    p[seeds] = 1.0 / len(seeds)
    x = p.copy()
    mt = m.T.tocsr()
    for _ in range(iters):
        x = alpha * (mt @ (x * inv)) + (1 - alpha) * p
    return x * len(seeds)  # mass per seed = 1, so folds with fewer seeds stay comparable


def label_free_features(labels: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    g = labels[["domain"]].merge(nodes, on="domain", how="left").set_index(labels.index)
    in_graph = g["vid"].notna()
    return pd.DataFrame({
        "graph_present": in_graph.astype(int),
        "graph_log_in_deg": np.log1p(g["in_deg"]),
        "graph_log_out_deg": np.log1p(g["out_deg"]),
        "graph_recip_frac": g["recip"] / g["out_deg"].where(g["out_deg"] > 0),
        "graph_log_hosts": np.log1p(g["n_hosts"]),
        "graph_log_harmonic": np.log10(g["hc_val"].where(g["hc_val"] > 0)),
        "graph_log_pagerank": np.log10(g["pr_val"].where(g["pr_val"] > 0)),
    }, index=labels.index)


def seeded_feature_fn(labels: pd.DataFrame, nodes: pd.DataFrame, src: np.ndarray, dst: np.ndarray):
    """Returns fn(bad_mask, good_mask) -> seeded graph features for every label row."""
    vid_of = labels["domain"].map(nodes.set_index("domain")["vid"])
    present = vid_of.notna().to_numpy()
    all_ids, inv = np.unique(np.concatenate([src, dst, vid_of[present].to_numpy(np.int64)]),
                             return_inverse=True)
    n = len(all_ids)
    s_idx, d_idx = inv[:len(src)], inv[len(src):len(src) + len(dst)]
    row_idx = inv[len(src) + len(dst):]  # subgraph index of each present label row
    adj = sp.csr_matrix((np.ones(len(s_idx)), (s_idx, d_idx)), shape=(n, n))
    adj.data[:] = 1.0  # collapse duplicates
    undirected = ((adj + adj.T) > 0).astype(np.float64).tocsr()

    def fn(bad: np.ndarray, good: np.ndarray) -> pd.DataFrame:
        bad_seeds = row_idx[bad[present]]
        good_seeds = row_idx[good[present]]
        anti = ppr(adj, bad_seeds, reverse=True)
        trust = ppr(adj, good_seeds)
        bad_vec = np.zeros(n)
        bad_vec[bad_seeds] = 1
        n_bad_nbrs = undirected @ bad_vec
        res = pd.DataFrame(np.nan, index=labels.index,
                           columns=["graph_log_anti_trust", "graph_log_trust", "graph_bad_neighbours"])
        res.loc[present, "graph_log_anti_trust"] = np.log10(anti[row_idx] + 1e-9)
        res.loc[present, "graph_log_trust"] = np.log10(trust[row_idx] + 1e-9)
        res.loc[present, "graph_bad_neighbours"] = n_bad_nbrs[row_idx]
        return res

    return fn


def load(gdir: Path | None = None):
    gdir = gdir or DATA / "graph"
    nodes = pd.read_parquet(gdir / "nodes.parquet")
    e = np.load(gdir / "edges.npz")
    return nodes, e["src"], e["dst"]
