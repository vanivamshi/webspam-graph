# Results

Train: domains first reported before 2026-09-01. Test: reported on or after it. Link graph: Common Crawl `cc-main-2026-jun-jul-aug` (crawled before the cutoff). Metric of record: recall of malicious domains at a 1% false-positive rate on benign test domains.

## Data

| split   |   benign |   malicious |
|:--------|---------:|------------:|
| test    |     5417 |        2467 |
| train   |     4583 |        2097 |

525 PhishTank domains were dropped because they are in the Tranco top 100k (hosting platforms or compromised legitimate sites).

Signal coverage (share of domains):

|                        |   rdap_age |   in_graph |   resolves_now |
|:-----------------------|-----------:|-----------:|---------------:|
| ('test', 'benign')     |      0.693 |      0.78  |          0.896 |
| ('test', 'malicious')  |      0.826 |      0.099 |          0.329 |
| ('train', 'benign')    |      0.594 |      0.768 |          0.9   |
| ('train', 'malicious') |      0.731 |      0.577 |          0.821 |

## Detection (test period)

| experiment                                                               |   ROC AUC |   PR AUC | recall@1%FPR (95% CI)   |
|:-------------------------------------------------------------------------|----------:|---------:|:------------------------|
| lexical only                                                             |     0.786 |    0.702 | 26.2 (24.3–28.9)        |
| registration only                                                        |     0.85  |    0.804 | 54.0 (52.0–56.2)        |
| graph only                                                               |     0.77  |    0.546 | 0.5 (0.2–0.8)           |
| cluster only                                                             |     0.421 |    0.281 | 0.2 (0.1–0.4)           |
| main (lexical+registration+graph+cluster)                                |     0.908 |    0.866 | 56.5 (54.7–58.7)        |
| main, logistic regression                                                |     0.877 |    0.808 | 37.6 (33.3–40.5)        |
| main without lexical                                                     |     0.893 |    0.847 | 55.4 (53.3–57.6)        |
| main without registration                                                |     0.874 |    0.783 | 29.4 (26.3–32.4)        |
| main without graph                                                       |     0.867 |    0.833 | 54.3 (52.3–56.7)        |
| main without cluster                                                     |     0.904 |    0.863 | 56.5 (54.3–59.0)        |
| main + current DNS (optimistic)                                          |     0.933 |    0.907 | 63.0 (60.7–66.3)        |
| graph only, trained on last 6 months only                                |     0.834 |    0.61  | 0.4 (0.2–0.7)           |
| main (lexical+registration+graph+cluster), trained on last 6 months only |     0.923 |    0.883 | 56.3 (53.9–59.0)        |

### Only test domains present in the link graph

| experiment                                |   n malicious |   n benign |   ROC AUC |   recall@1%FPR |
|:------------------------------------------|--------------:|-----------:|----------:|---------------:|
| graph only                                |           245 |       4224 |     0.714 |            4.1 |
| main (lexical+registration+graph+cluster) |           245 |       4224 |     0.778 |            8.2 |

### Only test domains with a usable RDAP creation date

| experiment                                |   n malicious |   n benign |   ROC AUC |   recall@1%FPR |
|:------------------------------------------|--------------:|-----------:|----------:|---------------:|
| registration only                         |          2037 |       3756 |     0.91  |           64.8 |
| main (lexical+registration+graph+cluster) |          2037 |       3756 |     0.944 |           67.7 |

## Robustness: renaming malicious domains to benign-looking words (recall@1%FPR, %)

| experiment                                |   recall_clean |   recall_after_renaming |
|:------------------------------------------|---------------:|------------------------:|
| lexical only                              |           26.2 |                     0.4 |
| graph only                                |            0.5 |                     0.5 |
| main (lexical+registration+graph+cluster) |           56.5 |                    55.6 |

## Top features (main model)

|                      | share of gain   |
|:---------------------|:----------------|
| reg_log_age_days     | 16.1%           |
| tld                  | 9.9%            |
| graph_log_in_deg     | 9.9%            |
| graph_log_pagerank   | 7.4%            |
| graph_log_harmonic   | 6.3%            |
| lex_entropy          | 5.7%            |
| graph_log_hosts      | 4.9%            |
| graph_log_anti_trust | 4.8%            |
| registrar            | 4.8%            |
| lex_vowel_ratio      | 4.8%            |
| lex_len              | 3.8%            |
| graph_log_out_deg    | 3.6%            |
| graph_log_trust      | 3.4%            |
| lex_min_edit_top     | 3.0%            |
| graph_recip_frac     | 2.9%            |

## Coordinated clusters

**historical attributes only** (reg_burst, cocite, links_to): 381 clusters of 2+ domains (largest 22); 222 all-malicious, 139 all-benign, 20 mixed. Domains in clusters: 592 malicious, 520 benign.

Guilt by association on the test period (flag if the cluster holds a known-bad train domain and no known-benign one): 13 flagged, precision 46.2%, recall 0.2%, benign FPR 0.1%.

Online guilt by association (flag if a cluster-mate was reported malicious *earlier*, train or test, and none is known-benign): 339 flagged, precision 97.3%, recall 13.4%, benign FPR 0.2%.

**including current DNS** (reg_burst, cocite, links_to, ip, ns, mx): 552 clusters of 2+ domains (largest 25); 262 all-malicious, 225 all-benign, 65 mixed. Domains in clusters: 833 malicious, 842 benign.

Guilt by association on the test period (flag if the cluster holds a known-bad train domain and no known-benign one): 56 flagged, precision 62.5%, recall 1.4%, benign FPR 0.4%.

Online guilt by association (flag if a cluster-mate was reported malicious *earlier*, train or test, and none is known-benign): 420 flagged, precision 94.3%, recall 16.1%, benign FPR 0.4%.

Largest malicious clusters (historical attributes):

|   size |   malicious | linked via                                | sample                                                                   |
|-------:|------------:|:------------------------------------------|:-------------------------------------------------------------------------|
|     10 |          10 | links_to ×481, cocite ×137, reg_burst ×10 | 8-digital.net, guangtui.net, hebiyukang.net, mo25.net                    |
|      8 |           8 | reg_burst ×8                              | ctwyue.cfd, jiangpudianji.cfd, jinggongdq.cfd, mywqlife.cfd              |
|      6 |           6 | reg_burst ×6                              | mmw-hmmwr.cfd, mmw-inmffm.cfd, mmw-mphmm.cfd, mmw-muph.cfd               |
|      6 |           6 | reg_burst ×6                              | ee-leeconic.cfd, eew-lumineewry.cfd, eew-petrichor.cfd, eew-susurrus.cfd |
|      6 |           6 | reg_burst ×6                              | desptitod.com, maverif01.com, maverif02.com, maverif03.com               |
