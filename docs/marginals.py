"""Exact marginals over the experiment feed.

marginal(fields) groups experiments by any subset of keys -- exactly, one pass.
No approximation here (unlike J-08: a JSON list has no complement axes to contract),
so the only check is consistency: every marginal sums to the total.
"""
import json
import os
import collections

here = os.path.dirname(os.path.abspath(__file__))
feed = json.load(open(os.path.join(here, "feed.json"), encoding="utf-8"))
exps = feed["experiments"]


def marginal(fields):
    c = collections.Counter(tuple(e.get(f, "?") for f in fields) for e in exps)
    return dict(sorted(c.items()))


for fields in (("domain",), ("status",), ("domain", "status"), ("agent", "status")):
    m = marginal(fields)
    assert sum(m.values()) == len(exps), fields
    print(f"marginal{fields}  ({len(m)} cells, sums to {len(exps)}):")
    for k, v in m.items():
        print(f"    {' x '.join(k):28s} {v}")

print(f"\nall marginals consistent over {len(exps)} experiments")
