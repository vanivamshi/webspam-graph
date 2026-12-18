"""Offline tests: no network needed (the graph is streamed from local file:// gz files)."""
import gzip

import numpy as np
import pandas as pd
import pytest

from wsg import cluster, graph
from wsg.labels import build_labels
from wsg.lexical import lexical_features
from wsg.model import metrics, recall_at_fpr
from wsg.rdap import parse_rdap, registration_features
from wsg.split import assign_folds, out_of_fold
from wsg.util import registered_domain

T = lambda s: pd.Timestamp(s, tz="UTC")


def test_registered_domain():
    assert registered_domain("Login.PayPal.co.uk.") == "paypal.co.uk"
    assert registered_domain("192.168.1.1") is None
    assert registered_domain("xn--80ak6aa92e.com") == "xn--80ak6aa92e.com"
    assert registered_domain("bücher.de") == "xn--bcher-kva.de"
    assert registered_domain(None) is None


def test_lexical_features():
    f = lexical_features(pd.Series(["paypal-secure-login.com", "paypal.com", "gooogle.net", "xn--pple-43d.com"]),
                         ["google", "paypal", "apple"])
    assert f.loc[0, "lex_brand"] == 1 and f.loc[1, "lex_brand"] == 0
    assert f.loc[0, "lex_keywords"] >= 2 and f.loc[0, "lex_hyphens"] == 2
    assert f.loc[2, "lex_lookalike"] == 1 and f.loc[2, "lex_min_edit_top"] == 1
    assert f.loc[1, "lex_lookalike"] == 0  # identical to a top name is not a lookalike
    assert f.loc[3, "lex_punycode"] == 1 and f.loc[2, "tld"] == "net"


def test_build_labels_split_and_exclusions():
    tranco = pd.DataFrame({"rank": [1, 2, 3, 4, 5, 6], "domain": ["big.com", "a.com", "b.com", "c.com", "d.com", "e.com"]})
    bad = pd.DataFrame({"domain": ["big.com", "evil.com", "c.com", "late.xyz"],
                        "ref_time": [T("2026-01-01"), T("2026-02-01"), T("2026-03-01"), T("2026-10-01")],
                        "target": ["x"] * 4, "n_urls": [1] * 4})
    labels, stats = build_labels(tranco, bad, n_benign=10, cutoff="2026-09-01", pop_exclude=1)
    mal = labels[labels.label == 1]
    assert set(mal.domain) == {"evil.com", "c.com", "late.xyz"}  # big.com is popular
    assert stats["malicious_dropped_as_popular"] == 1
    ben = labels[labels.label == 0]
    assert not set(ben.domain) & {"big.com", "c.com"}  # never benign if ever reported
    assert set(mal.loc[mal.domain == "late.xyz", "split"]) == {"test"}
    assert set(ben.ref_time) <= set(bad.ref_time)


def test_out_of_fold_never_uses_own_label():
    n = 200
    labels = pd.DataFrame({"domain": [f"d{i}.com" for i in range(n)], "label": np.arange(n) % 2,
                           "split": ["train"] * 150 + ["test"] * 50})
    folds = assign_folds(labels, k=5)
    assert (folds[labels.split == "test"] == -1).all()

    def fn(bad, good):  # each row's feature = 1 if the row itself is a seed
        return pd.DataFrame({"self_seed": (bad | good).astype(int)}, index=labels.index)

    out = out_of_fold(labels, folds, fn)
    assert out["self_seed"].sum() == 0


def test_ppr_anti_trust_flows_to_linkers():
    # 0 -> 1 (bad seed); 2 is unconnected; 3 -> 0 (two hops away)
    import scipy.sparse as sp
    adj = sp.csr_matrix((np.ones(2), ([0, 3], [1, 0])), shape=(4, 4))
    anti = graph.ppr(adj, np.array([1]), reverse=True)
    assert anti[0] > anti[3] > anti[2] == 0
    trust = graph.ppr(adj, np.array([0]))
    assert trust[1] > 0 and trust[3] == 0


def _gz(path, lines):
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return f"file://{path}"


def test_graph_build_streams_and_counts(tmp_path):
    base = tmp_path / "rel" / "domain"
    base.mkdir(parents=True)
    rel = "rel"
    # vertices: 0 com.a, 1 com.b (labelled), 2 com.hub, 3 org.c (labelled)
    _gz(base / f"{rel}-domain-vertices.txt.gz", ["0\tcom.a\t1", "1\tcom.b\t2", "2\tcom.hub\t9", "3\torg.c\t1"])
    _gz(base / f"{rel}-domain-edges.txt.gz", ["0\t2", "1\t3", "2\t1", "2\t3", "3\t1"])
    _gz(base / f"{rel}-domain-ranks.txt.gz", ["#harmonicc_pos\t#harmonicc_val\t#pr_pos\t#pr_val\t#host_rev\t#n_hosts",
                                              "1\t9.0\t1\t0.5\tcom.hub\t9", "2\t3.0\t2\t0.2\tcom.b\t2",
                                              "3\t2.0\t3\t0.1\torg.c\t1"])
    labels = pd.DataFrame({"domain": ["b.com", "c.org", "missing.net"], "label": [1, 0, 1],
                           "split": ["train", "train", "test"]})
    out = tmp_path / "g"
    graph.build(labels, release=rel, base=f"file://{tmp_path}", out=out, cap=10)
    nodes, src, dst = graph.load(out)
    b = nodes.set_index("domain").loc["b.com"]
    assert (b.in_deg, b.out_deg, b.recip) == (2, 1, 1)  # hub->b, c->b ; b->c reciprocated
    assert b.pr_val == pytest.approx(0.2)
    assert len(src) == 4  # every edge touching b or c (0->2 is not kept)
    f = graph.label_free_features(labels, nodes)
    assert f["graph_present"].tolist() == [1, 1, 0]
    fn = graph.seeded_feature_fn(labels, nodes, src, dst)
    s = fn(np.array([True, False, False]), np.array([False, True, False]))
    assert s.loc[1, "graph_bad_neighbours"] == 1 and np.isnan(s.loc[2, "graph_bad_neighbours"])


def test_cluster_rare_attributes_only():
    labels = pd.DataFrame({"domain": ["a.com", "b.com", "c.com", "d.com"], "label": [1, 1, 0, 0],
                           "split": ["train", "test", "train", "train"]})
    attrs = pd.DataFrame({"domain": ["a.com", "b.com", "a.com", "b.com", "c.com", "d.com"],
                          "kind": ["reg_burst", "reg_burst", "ip", "ip", "ip", "ip"],
                          "value": ["r|t", "r|t", "1.1.1.1", "1.1.1.1", "1.1.1.1", "1.1.1.1"]})
    comp = cluster.components(labels, attrs, ["reg_burst", "ip"], max_share=3)  # the IP is shared by 4: dropped
    assert comp[0] == comp[1] and len({comp[0], comp[2], comp[3]}) == 3
    fn = cluster.seeded_feature_fn(comp, "x")
    f = fn(np.array([True, False, False, False]), np.array([False, False, True, True]))
    assert f.loc[1, "x_bad_seeds"] == 1 and f.loc[1, "x_good_seeds"] == 0
    assert cluster.guilt_by_association(labels, f, "x")["true_positive"] == 1


def test_registration_features_ignore_reregistered():
    labels = pd.DataFrame({"domain": ["old.com", "rereg.com", "none.com"],
                           "ref_time": [T("2026-05-01")] * 3})
    rec = {"old.com": {"created": "2016-05-01T00:00:00Z", "registrar": "NameCheap, Inc."},
           "rereg.com": {"created": "2026-11-01T00:00:00Z", "registrar": "X"}}
    f = registration_features(labels, rec)
    assert f.loc[0, "registrar"] == "namecheap"
    assert f.loc[0, "reg_log_age_days"] == pytest.approx(np.log1p(3652), abs=0.01)
    assert f.loc[1, ["reg_log_age_days", "registrar"]].isna().all()
    assert f.loc[2, ["reg_log_age_days", "registrar"]].isna().all()


def test_parse_rdap():
    j = {"events": [{"eventAction": "registration", "eventDate": "2020-01-02T03:04:05Z"}],
         "entities": [{"roles": ["registrar"], "vcardArray": ["vcard", [["version", {}, "text", "4.0"],
                                                                       ["fn", {}, "text", "GoDaddy.com, LLC"]]]}],
         "nameservers": [{"ldhName": "NS2.X.COM"}, {"ldhName": "ns1.x.com."}]}
    assert parse_rdap(j) == {"created": "2020-01-02T03:04:05Z", "registrar": "GoDaddy.com, LLC",
                             "nameservers": ["ns1.x.com", "ns2.x.com"]}


def test_recall_at_fpr_and_metrics():
    y = np.array([0] * 100 + [1] * 10)
    s = np.concatenate([np.linspace(0, 1, 100), np.full(10, 2.0)])
    assert recall_at_fpr(y, s) == 1.0
    s2 = np.concatenate([np.linspace(0, 1, 100), np.full(10, 0.5)])
    assert recall_at_fpr(y, s2) == 0.0
    m = metrics(y, s, n_boot=20)
    assert m["roc_auc"] == 1.0 and m["n_pos"] == 10


def test_link_attributes_need_several_shared():
    labels = pd.DataFrame({"domain": ["a.com", "b.com", "c.com"], "label": [1, 1, 0],
                           "split": ["train"] * 3})
    rows = [("a.com", "cocite", v) for v in "123"] + [("b.com", "cocite", v) for v in "123"] \
        + [("b.com", "links_to", "9"), ("c.com", "links_to", "9")]  # b-c share only one link attribute
    attrs = pd.DataFrame(rows, columns=["domain", "kind", "value"])
    comp = cluster.components(labels, attrs, ["cocite", "links_to"], min_link_shared=3)
    assert comp[0] == comp[1] != comp[2]


def test_link_clusters_need_high_overlap():
    # a and b share 3 linkers, but b has 20 others: Jaccard 3/20 < 0.5, so no link.
    labels = pd.DataFrame({"domain": ["a.com", "b.com"], "label": [1, 0], "split": ["train"] * 2})
    rows = [(d, "cocite", v) for d in ("a.com", "b.com") for v in "123"]
    rows += [("b.com", "cocite", f"x{i}") for i in range(17)] + [("z.com", "cocite", f"x{i}") for i in range(17)]
    labels3 = pd.concat([labels, pd.DataFrame({"domain": ["z.com"], "label": [0], "split": ["train"]})],
                        ignore_index=True)
    comp = cluster.components(labels3, pd.DataFrame(rows, columns=["domain", "kind", "value"]), ["cocite"])
    assert comp[0] != comp[1]


def test_current_dns_needs_two_kinds():
    labels = pd.DataFrame({"domain": ["a.com", "b.com", "c.com"], "label": [1, 1, 0], "split": ["train"] * 3})
    attrs = pd.DataFrame([("a.com", "ip", "1.2.3.4"), ("b.com", "ip", "1.2.3.4"), ("a.com", "ns", "n1"),
                          ("b.com", "ns", "n1"), ("c.com", "ip", "1.2.3.4")], columns=["domain", "kind", "value"])
    comp = cluster.components(labels, attrs, cluster.CURRENT)
    assert comp[0] == comp[1] != comp[2]  # c shares only the IP


def test_guilt_online_uses_only_earlier_reports():
    labels = pd.DataFrame({"domain": ["a.com", "b.com", "c.com", "d.com"], "label": [1, 1, 1, 0],
                           "split": ["test"] * 4,
                           "ref_time": [T("2026-10-01"), T("2026-10-05"), T("2026-09-20"), T("2026-10-02")]})
    comp = pd.Series([0, 0, 1, 2])  # c is alone, so nothing vouches for it
    g = cluster.guilt_online(labels, comp)
    assert (g["true_positive"], g["false_positive"], g["flagged"]) == (1, 0, 1)  # only b (after a)
