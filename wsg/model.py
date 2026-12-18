"""Train on the pre-cutoff period, test on the post-cutoff period; ablate feature families."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DATA, RESULTS, SEED
from .features import CATEGORICAL, families, top_slds
from .lexical import lexical_features
from .util import split_domain

MAIN = ["lexical", "registration", "graph", "cluster"]
FPR = 0.01


# ---------- metrics ----------

def threshold_at_fpr(neg_scores: np.ndarray, fpr: float = FPR) -> float:
    return float(np.quantile(neg_scores, 1 - fpr, method="higher"))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float = FPR) -> float:
    return float(np.mean(s[y == 1] > threshold_at_fpr(s[y == 0], fpr)))


def metrics(y: np.ndarray, s: np.ndarray, n_boot: int = 300, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(recall_at_fpr(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_pos": int(len(pos)), "n_neg": int(len(neg)),
            "roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
            "recall_at_1pct_fpr": recall_at_fpr(y, s), "recall_ci95": [float(lo), float(hi)]}


# ---------- models ----------

def encode_categoricals(tr: pd.DataFrame, te: pd.DataFrame, min_count: int = 5):
    tr, te = tr.copy(), te.copy()
    for c in [c for c in CATEGORICAL if c in tr.columns]:
        vc = tr[c].value_counts()
        keep = set(vc[vc >= min_count].index)
        cats = sorted(keep) + ["__other__"]
        for df in (tr, te):
            v = df[c].where(df[c].isna() | df[c].isin(keep), "__other__")
            df[c] = pd.Categorical(v, categories=cats)
    return tr, te


def lgbm() -> LGBMClassifier:
    return LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          random_state=SEED, verbose=-1)


def fit_predict(kind: str, Xtr, ytr, Xte):
    Xtr, Xte = encode_categoricals(Xtr, Xte)
    if kind == "lgbm":
        m = lgbm().fit(Xtr, ytr)
        return m, m.predict_proba(Xte)[:, 1]
    cat = [c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)]
    num = [c for c in Xtr.columns if c not in cat]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                            keep_empty_features=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="__na__"),
                              OneHotEncoder(handle_unknown="ignore")), cat)])
    to_obj = lambda X: X.astype({c: object for c in cat})
    m = make_pipeline(pre, LogisticRegression(max_iter=3000, C=1.0)).fit(to_obj(Xtr), ytr)
    return m, m.predict_proba(to_obj(Xte))[:, 1]


# ---------- robustness ----------

def evade_names(domains: pd.Series, benign_train: pd.Series, seed: int = SEED) -> pd.Series:
    """Cheap lexical evasion: two benign-looking words + .com, as a careful attacker would register."""
    words = [s for s in (split_domain(d)[0] for d in benign_train) if s.isalpha() and 4 <= len(s) <= 9]
    rng = np.random.default_rng(seed)
    a, b = rng.choice(words, len(domains)), rng.choice(words, len(domains))
    return pd.Series([f"{x}{y}.com" for x, y in zip(a, b)], index=domains.index)


# ---------- experiment grid ----------

def run() -> dict:
    df = pd.read_parquet(DATA / "features.parquet")
    fam = families(df.columns)
    fam = {k: v for k, v in fam.items() if v}
    main = [f for f in MAIN if f in fam]
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    ytr, yte = tr["label"].to_numpy(), te["label"].to_numpy()

    def cols(fams):
        return [c for f in fams for c in fam[f]]

    configs = [(f"{f} only", "lgbm", [f]) for f in fam if f != "current_dns"]
    configs += [("main (" + "+".join(main) + ")", "lgbm", main),
                ("main, logistic regression", "lr", main)]
    configs += [(f"main without {f}", "lgbm", [g for g in main if g != f]) for f in main]
    if "current_dns" in fam:
        configs.append(("main + current DNS (optimistic)", "lgbm", main + ["current_dns"]))

    results, scores, models = [], {}, {}
    for name, kind, fams in configs:
        m, s = fit_predict(kind, tr[cols(fams)], ytr, te[cols(fams)])
        scores[name], models[name] = s, m
        results.append({"experiment": name, "model": kind, **metrics(yte, s)})
        print(f"{name:45s} AUC={results[-1]['roc_auc']:.3f} R@1%FPR={results[-1]['recall_at_1pct_fpr']:.3f}",
              flush=True)

    main_name = "main (" + "+".join(main) + ")"

    # Training window: older PhishTank reports that are still online skew toward long-lived
    # (often compromised) sites; recent reports skew toward fresh registrations like the test set.
    recent = tr["ref_time"] >= tr["ref_time"].max() - pd.Timedelta(days=183)
    for name, fams in (("graph only", ["graph"]), (main_name, main)):
        label = f"{name}, trained on last 6 months only"
        _, s = fit_predict("lgbm", tr.loc[recent, cols(fams)], ytr[recent.to_numpy()], te[cols(fams)])
        scores[label] = s
        results.append({"experiment": label, "model": "lgbm", **metrics(yte, s)})
        print(f"{label:45s} AUC={results[-1]['roc_auc']:.3f} R@1%FPR={results[-1]['recall_at_1pct_fpr']:.3f}",
              flush=True)

    subsets = {}
    if "graph" in fam:
        g = te["graph_present"].to_numpy() == 1
        subsets["test domains present in the link graph"] = {
            n: metrics(yte[g], scores[n][g]) for n in ("graph only", main_name)}
    r = te["reg_log_age_days"].notna().to_numpy()
    subsets["test domains with a usable RDAP creation date"] = {
        n: metrics(yte[r], scores[n][r]) for n in ("registration only", main_name)}

    # Robustness: rename every malicious test domain, recompute lexical features only.
    tops = top_slds()
    bad = te["label"] == 1
    evaded = te.copy()
    new = evade_names(te.loc[bad, "domain"], tr.loc[tr["label"] == 0, "domain"])
    lex = lexical_features(new, tops)
    evaded.loc[bad, lex.columns] = lex
    robust = []
    for name in ("lexical only", "graph only", main_name):
        if name not in models:
            continue
        fams = next(c[2] for c in configs if c[0] == name)
        _, te_enc = encode_categoricals(tr[cols(fams)], evaded[cols(fams)])
        s_ev = models[name].predict_proba(te_enc)[:, 1]
        thr = threshold_at_fpr(scores[name][yte == 0])  # threshold fixed on clean benign traffic
        robust.append({"experiment": name,
                       "recall_clean": float(np.mean(scores[name][yte == 1] > thr)),
                       "recall_after_renaming": float(np.mean(s_ev[yte == 1] > thr))})

    imp = pd.Series(models[main_name].booster_.feature_importance("gain"),
                    index=models[main_name].booster_.feature_name()).sort_values(ascending=False)
    imp = (imp / imp.sum()).head(15)

    coverage = df.assign(
        rdap_age=df["reg_log_age_days"].notna(),
        in_graph=df.get("graph_present", pd.Series(0, index=df.index)) == 1,
        resolves_now=df["dns_resolves"] == 1,
    ).groupby(["split", "label"])[["rdap_age", "in_graph", "resolves_now"]].mean().round(3)

    out = {"results": results, "subsets": subsets, "robustness": robust,
           "importance": imp.round(4).to_dict(),
           "coverage": coverage.reset_index().to_dict("records"),
           "counts": df.groupby(["split", "label"]).size().rename("n").reset_index().to_dict("records")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))
    return out
