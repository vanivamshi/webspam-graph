"""python -m wsg {labels,rdap,dns,graph,features,train,report,all}"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import CC_GRAPH_BASE, CUTOFF, DATA, GRAPH_RELEASE


def main() -> None:
    p = argparse.ArgumentParser(prog="wsg")
    p.add_argument("step", choices=["labels", "rdap", "dns", "graph", "features", "train", "report", "all"])
    p.add_argument("--n-benign", type=int, default=10_000)
    p.add_argument("--cutoff", default=CUTOFF)
    p.add_argument("--release", default=GRAPH_RELEASE)
    p.add_argument("--graph-base", default=CC_GRAPH_BASE)
    p.add_argument("--refresh", action="store_true", help="re-download the label feeds")
    a = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    steps = ["labels", "rdap", "dns", "graph", "features", "train", "report"] if a.step == "all" else [a.step]

    for step in steps:
        print(f"== {step}", flush=True)
        if step == "labels":
            from . import labels
            labels.run(a.n_benign, a.cutoff, a.refresh)
            continue
        lab = pd.read_parquet(DATA / "labels.parquet")
        if step == "rdap":
            from . import rdap
            rdap.fetch(lab["domain"].tolist())
        elif step == "dns":
            from . import dns_infra
            dns_infra.fetch(lab["domain"].tolist())
        elif step == "graph":
            from . import graph
            graph.build(lab, a.release, a.graph_base)
        elif step == "features":
            from . import features
            features.build()
        elif step == "train":
            from . import model
            model.run()
        elif step == "report":
            from . import report
            print(report.write())


if __name__ == "__main__":
    main()
