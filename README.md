# webspam-graph: detecting malicious domains from link-graph, registration and coordination signals

Which signals catch phishing domains, how early, and do they survive an adversary who picks a
harmless-looking name? And can the networks behind the domains be found, not just single domains?

This repo builds a labelled set of domains, extracts four families of signals, trains on domains
reported before a cutoff date and tests on domains reported after it, and ablates each family.
Full results are in [results/SUMMARY.md](results/SUMMARY.md).

## Findings (14,564 domains; test = Sep–Dec 2026)

Metric of record: recall of malicious domains at a 1% false-positive rate.

| | recall@1%FPR | ROC AUC |
|---|---|---|
| all historical signals (LightGBM) | **56.5%** (54.7–58.7) | 0.908 |
| same, logistic regression | 37.6% | 0.877 |
| registration only | 54.0% | 0.850 |
| lexical only | 26.2% | 0.786 |
| link graph only | 0.5% | 0.770 |
| + current DNS (optimistic upper bound) | 63.0% | 0.933 |

1. **Domain age is the strongest single signal.** Dropping registration data halves recall
   (56.5% → 29.4%). On domains with a usable creation date, recall reaches 67.7%.
2. **Lexical signals are brittle.** Renaming every malicious test domain to two benign-looking
   words drops the lexical-only model from 26.2% to 0.4% recall. The full model barely moves
   (56.5% → 55.6%), because age, registrar and the graph don't change when the name does.
3. **A pre-cutoff link graph can't see fresh phishing domains.** Only 10% of malicious test
   domains appear in the crawl, against 78% of benign ones. Every absent domain gets the same
   graph score, so graph features rank well overall (AUC 0.77) but catch almost nothing at a
   1% FPR budget. On domains present in the graph they reach 4.1%. Link signals belong to
   long-lived SEO spam, not to phishing domains that live for days.
4. **Coordination is precise but short-lived.** Rare-attribute clusters are 94% single-class
   (222 all-malicious, 139 all-benign, 20 mixed), and reveal bulk registrations such as 8
   `.cfd` names registered at the same registrar in the same hour. Used across the train/test
   cutoff they catch almost nothing, because campaigns rarely span months. Used **online**,
   flagging a domain when a cluster-mate was reported earlier, they reach **97.3% precision at
   13.4% recall** with a 0.2% benign FPR, using historical attributes only.
5. **Feed survivorship shifts the training data.** PhishTank's still-online feed holds older
   reports that skew toward long-lived (often compromised) sites: 58% of malicious training
   domains are in the crawl graph, against 10% in the test period. Training on the last six
   months only raises AUC (0.908 → 0.923) but leaves recall at 1% FPR unchanged.

## Data

| Role | Source | Notes |
|---|---|---|
| Malicious | [PhishTank](https://phishtank.org) verified-online feed | dated by first submission |
| Benign | [Tranco](https://tranco-list.eu) top 1M, uniform sample | mostly long-tail sites, not just famous ones |
| Link graph | [Common Crawl domain graph](https://commoncrawl.org/web-graphs), release crawled *before* the cutoff | 1.7B edges, streamed, never stored |
| Registration | RDAP, queried at each registry through the IANA bootstrap | creation date and registrar |
| Infrastructure | live DNS (A, NS, MX) + origin ASN via Team Cymru | collected today, see leakage below |

The unit is the registered domain (eTLD+1). PhishTank domains in the Tranco top 100k are
dropped: they are hosting platforms or compromised legitimate sites, not attacker-registered
domains. Nothing here fetches a phishing page: every signal comes from feeds, registries, DNS and
an archived crawl graph.

## Signals

| Family | Features |
|---|---|
| `lexical` | length, entropy, digits, hyphens, vowel ratio, consonant runs, TLD, punycode, brand tokens, phishing keywords, edit distance to the nearest top-1000 name (typosquatting) |
| `registration` | domain age at report time, registrar |
| `graph` | in the crawl graph at all, in/out-degree, link reciprocity, hosts, harmonic centrality, PageRank; **TrustRank** from benign seeds, **anti-TrustRank** from malicious seeds, number of known-bad neighbours |
| `cluster` | size of the domain's coordination cluster and how many known-bad / known-benign domains it contains |
| `current_dns` | resolves today, NXDOMAIN, record counts, ASN, nameserver provider, plus clusters that also use IP, nameserver and mail-server sharing |

**Coordination clusters.** Two domains are linked when they share a *rare* attribute, one shared
by 2 to 25 labelled domains: the same registrar and creation hour (bulk registration), the
same linking page in the pre-cutoff graph (co-citation, the link-farm signature), or the same
rare link target. Popular attributes such as a CDN IP or a web directory are dropped, because
sharing them says nothing about common ownership. Connected components are the clusters.

## Evaluation design

- **Split by time.** Train on domains first reported before 2026-09-01; test on later ones. The
  link graph is built from crawls that end before the cutoff. Benign domains get reference
  times drawn from the malicious distribution, so both classes span the split equally.
- **Metric of record: recall at a 1% false-positive rate**, with a bootstrap 95% CI, alongside
  ROC and PR AUC. Abuse systems run at a fixed low false-positive budget, so AUC alone hides
  what matters.
- **Label-seeded features are computed out of fold.** TrustRank, anti-TrustRank, bad-neighbour
  counts and cluster composition use known labels as seeds. A train row only ever sees seeds
  from the other four folds; test rows see all train seeds; test labels are never seeds
  (`tests/test_wsg.py::test_out_of_fold_never_uses_own_label`).
- **Ablations:** each family alone, all main families, and all main families minus each one. A
  logistic-regression baseline sits beside LightGBM.
- **Robustness:** every malicious test domain is renamed to two benign-looking words + `.com`
  and its lexical features recomputed; the threshold stays fixed on clean benign traffic.

### Leakage controls, and what is still optimistic

- Only *historical* registration fields are used: creation date and registrar. Status,
  nameservers, expiry and last-changed move when a domain is taken down, so they would leak the
  label. A creation date after the report means the domain was re-registered since, and both
  fields are discarded for it.
- **Current DNS is optimistic.** A domain taken down after its report may no longer resolve, or
  may point at a suspension page shared by other dead domains. That is why `current_dns` sits
  outside the main model and is reported separately as an upper bound.
- **Missing data is still informative.** Taken-down phishing domains are more likely to be
  missing from RDAP, and missing values can still carry signal through tree splits. The report
  therefore also scores only the test domains that have a usable creation date, and only those
  present in the link graph.
- **Selection bias.** Benign domains come from a popularity list and malicious ones from a report
  feed, so presence in the crawl graph separates them partly by construction. The
  graph-present subset shows what the graph signals add beyond presence.
- **Historical WHOIS and passive DNS** would remove the remaining look-ahead. They are paid
  data sources and are not used here.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m pytest -q tests          # offline, no network

.venv/bin/python -m wsg labels               # PhishTank + Tranco -> data/labels.parquet
.venv/bin/python -m wsg rdap                 # ~10 min, cached in data/rdap.jsonl (rerun resumes)
.venv/bin/python -m wsg dns                  # ~5 min,  cached in data/dns.jsonl
.venv/bin/python -m wsg graph                # streams ~13 GB from Common Crawl; ~25 min
.venv/bin/python -m wsg features
.venv/bin/python -m wsg train
.venv/bin/python -m wsg report               # -> results/SUMMARY.md
```

Options: `--n-benign`, `--cutoff`, `--release` (pick a graph release that ends before the cutoff).
Needs about 1 GB of disk for data; the graph step streams its input and holds only the edges that touch labelled domains in memory.

## Layout

```
wsg/labels.py      PhishTank + Tranco -> labelled, dated domains
wsg/lexical.py     domain-string features
wsg/rdap.py        RDAP via IANA bootstrap; historical registration features
wsg/dns_infra.py   live DNS + ASN (optimistic family)
wsg/graph.py       streamed Common Crawl graph; degrees, ranks, (anti-)TrustRank
wsg/cluster.py     rare-attribute coordination clusters; guilt-by-association
wsg/split.py       time split folds; out-of-fold seeded features
wsg/model.py       LightGBM / logistic regression, ablations, robustness
wsg/report.py      results/SUMMARY.md
```

## Next steps

- Shared analytics and ad IDs (Google Analytics, AdSense) and page templates from archived
  Common Crawl pages, a classic signal for private blog networks.
- Expansion: find *unlabelled* domains that share infrastructure with known-bad clusters
  (needs passive DNS or reverse-IP data).
- Certificate-transparency features (issuance bursts, shared SAN lists).
- The WEBSPAM-UK2007 host graph, for a classic link-spam benchmark beside phishing.
