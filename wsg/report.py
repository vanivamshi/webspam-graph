"""results/metrics.json + results/clusters.json -> results/SUMMARY.md"""
from __future__ import annotations

import json

import pandas as pd

from .config import DATA, GRAPH_RELEASE, RESULTS


def _pct(x):
    return f"{100 * x:.1f}"


def write() -> str:
    m = json.loads((RESULTS / "metrics.json").read_text())
    cl = json.loads((RESULTS / "clusters.json").read_text())
    stats = json.loads((DATA / "labels_stats.json").read_text())
    gmeta_p = DATA / "graph" / "meta.json"
    gmeta = json.loads(gmeta_p.read_text()) if gmeta_p.exists() else {}

    res = pd.DataFrame(m["results"])
    res["recall@1%FPR (95% CI)"] = res.apply(
        lambda r: f"{_pct(r.recall_at_1pct_fpr)} ({_pct(r.recall_ci95[0])}–{_pct(r.recall_ci95[1])})", axis=1)
    res["ROC AUC"] = res["roc_auc"].map("{:.3f}".format)
    res["PR AUC"] = res["pr_auc"].map("{:.3f}".format)

    counts = pd.DataFrame(m["counts"]).pivot(index="split", columns="label", values="n")
    counts.columns = ["benign", "malicious"]
    cov = pd.DataFrame(m["coverage"])
    cov["class"] = cov["label"].map({0: "benign", 1: "malicious"})
    cov = cov.drop(columns="label").set_index(["split", "class"])

    lines = [
        "# Results",
        "",
        f"Train: domains first reported before {stats['cutoff']}. Test: reported on or after it. "
        f"Link graph: Common Crawl `{gmeta.get('release', GRAPH_RELEASE)}` (crawled before the cutoff). "
        "Metric of record: recall of malicious domains at a 1% false-positive rate on benign test domains.",
        "",
        "## Data",
        "",
        counts.to_markdown(),
        "",
        f"{stats['malicious_dropped_as_popular']} PhishTank domains were dropped because they are in the "
        "Tranco top 100k (hosting platforms or compromised legitimate sites).",
        "",
        "Signal coverage (share of domains):",
        "",
        cov.to_markdown(),
        "",
        "## Detection (test period)",
        "",
        res[["experiment", "ROC AUC", "PR AUC", "recall@1%FPR (95% CI)"]].to_markdown(index=False),
        "",
    ]
    for title, d in m["subsets"].items():
        sub = pd.DataFrame([{"experiment": k, "n malicious": v["n_pos"], "n benign": v["n_neg"],
                             "ROC AUC": f"{v['roc_auc']:.3f}", "recall@1%FPR": _pct(v["recall_at_1pct_fpr"])}
                            for k, v in d.items()])
        lines += [f"### Only {title}", "", sub.to_markdown(index=False), ""]

    rob = pd.DataFrame(m["robustness"])
    if len(rob):
        rob["recall_clean"] = rob["recall_clean"].map(_pct)
        rob["recall_after_renaming"] = rob["recall_after_renaming"].map(_pct)
        lines += ["## Robustness: renaming malicious domains to benign-looking words (recall@1%FPR, %)", "",
                  rob.to_markdown(index=False), ""]

    imp = pd.Series(m["importance"]).map(lambda v: f"{100 * v:.1f}%").rename("share of gain")
    lines += ["## Top features (main model)", "", imp.to_frame().to_markdown(), ""]

    lines += ["## Coordinated clusters", ""]
    for key, title in (("clh", "historical attributes only"), ("clall", "including current DNS")):
        c = cl[key]
        g = c["guilt_by_association_test"]
        lines += [
            f"**{title}** ({', '.join(c['kinds'])}): {c['clusters_ge2']} clusters of 2+ domains "
            f"(largest {c['largest']}); {c['pure_malicious_clusters']} all-malicious, "
            f"{c['pure_benign_clusters']} all-benign, {c['mixed_clusters']} mixed. "
            f"Domains in clusters: {c['domains_in_clusters']['malicious']} malicious, "
            f"{c['domains_in_clusters']['benign']} benign.",
            "",
            f"Guilt by association on the test period (flag if the cluster holds a known-bad train domain "
            f"and no known-benign one): {g['flagged']} flagged, precision {_pct(g['precision'])}%, "
            f"recall {_pct(g['recall'])}%, benign FPR {_pct(g['benign_fpr'])}%.",
            "",
            f"Online guilt by association (flag if a cluster-mate was reported malicious *earlier*, "
            f"train or test, and none is known-benign): {c['guilt_online_test']['flagged']} flagged, "
            f"precision {_pct(c['guilt_online_test']['precision'])}%, "
            f"recall {_pct(c['guilt_online_test']['recall'])}%, "
            f"benign FPR {_pct(c['guilt_online_test']['benign_fpr'])}%.",
            "",
        ]
    top = cl["clh"]["top_malicious_clusters"][:5]
    if top:
        lines += ["Largest malicious clusters (historical attributes):", "",
                  pd.DataFrame([{"size": t["size"], "malicious": t["malicious"],
                                 "linked via": ", ".join(f"{k} ×{v}" for k, v in t["via"].items()),
                                 "sample": ", ".join(t["sample"][:4])} for t in top]).to_markdown(index=False),
                  ""]
    text = "\n".join(lines)
    (RESULTS / "SUMMARY.md").write_text(text)
    return text
