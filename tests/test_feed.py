"""Regression tests for the experiment feed and its generated artifacts.

These protect the numbers the dashboard shows: the feed's integrity, the pinned
headline results, and the determinism of the generated chart/MASTER.
Run: python -m pytest tests -q
"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")

with open(os.path.join(DOCS, "feed.json"), encoding="utf-8") as fh:
    FEED = json.load(fh)
EXPS = {e["id"]: e for e in FEED["experiments"]}


def test_feed_is_valid():
    """The full validator (schema, fields, report files, README links) passes."""
    r = subprocess.run([sys.executable, os.path.join(DOCS, "check_feed.py")],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_domain_marginal_sums():
    total = 0
    for d in FEED["domains"]:
        total += sum(1 for e in FEED["experiments"] if e["domain"] == d)
    assert total == len(FEED["experiments"])


# Headline numbers quoted in README.md and in the J-batch reports. Each one was
# produced by a run; if any of these changes, the published claim must change too.
PINNED = {
    "I-02": "0.6664",          # XENO BF16 ratio on Qwen2.5-0.5B
    "I-04": "0.6661",          # ZipNN baseline ratio
    "J-10": "3.55e-15",        # histogram softmax, lnZ error
    "J-16": "2.2e-16",         # RADIANCE, pruned == exhaustive
    "J-28": "0/20",            # acoustic surgery, oracle mismatches
    "J-29": "6.4e-14",         # hypocenter, exact vs reference
}


@pytest.mark.parametrize("eid,needle", sorted(PINNED.items()))
def test_pinned_headline(eid, needle):
    e = EXPS.get(eid)
    if e is None:
        pytest.skip(f"{eid} not in the feed yet")
    text = e.get("metric", "") + " " + e.get("detail", "")
    assert needle in text, f"{eid}: expected {needle!r} in the published metric/detail"


def test_no_unmeasured_placeholder():
    """A done experiment must carry a metric; statuses must be from the vocabulary."""
    for e in FEED["experiments"]:
        assert e["status"] in {"running", "done", "blocked", "queued"}, e["id"]
        if e["status"] == "done":
            assert e.get("metric"), f"{e['id']}: done without a metric"


def _generate(script):
    p = os.path.join(DOCS, script)
    r = subprocess.run([sys.executable, p], capture_output=True, text=True,
                       encoding="utf-8", cwd=DOCS)
    assert r.returncode == 0, r.stdout + r.stderr


def test_chart_is_deterministic():
    _generate("gen_chart.py")
    svg = os.path.join(DOCS, "assets", "overview.svg")
    first = open(svg, encoding="utf-8").read()
    _generate("gen_chart.py")
    assert open(svg, encoding="utf-8").read() == first


def test_master_is_deterministic():
    _generate("gen_master.py")
    md = os.path.join(DOCS, "MASTER.md")
    first = open(md, encoding="utf-8").read()
    _generate("gen_master.py")
    assert open(md, encoding="utf-8").read() == first
