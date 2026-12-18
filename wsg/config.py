"""Paths and run-wide defaults."""
import os
from pathlib import Path

DATA = Path(os.environ.get("WSG_DATA", "data"))
RESULTS = Path(os.environ.get("WSG_RESULTS", "results"))

# Generic client name: no personal contact details are sent to external services.
UA = "webspam-graph-research/0.1"

# Train on domains first reported before CUTOFF, test on those reported after it.
CUTOFF = "2026-09-01"
# Common Crawl domain graph built from crawls that end before CUTOFF, so the test
# period never leaks into graph features.
GRAPH_RELEASE = "cc-main-2026-jun-jul-aug"
CC_GRAPH_BASE = "https://data.commoncrawl.org/projects/hyperlinkgraph"

SEED = 0
