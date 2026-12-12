"""Dependency-free JSON fetch and inspection for the experiments dashboard.

The dashboard is a static page: index.html polls this feed on the client. These helpers
let a contributor or an agent pull the published feed and mine it -- counts per domain,
per status, per agent, and the headline metric of each experiment -- from any machine,
with the standard library only.

Usage:
    python tools/feed_query.py                      # fetch the published feed and summarize
    python tools/feed_query.py --local              # use docs/feed.json
    python tools/feed_query.py --domain ml          # only the ml experiments
    python tools/feed_query.py --status done --json # machine-readable output
"""
import argparse
import collections
import json
import sys
import urllib.request

LIVE = "https://raw.githubusercontent.com/bahira/experiments/main/docs/feed.json"
LOCAL = "docs/feed.json"


def load(source):
    if source.startswith("http"):
        with urllib.request.urlopen(source, timeout=30) as r:
            return json.load(r)
    with open(source, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=LIVE)
    ap.add_argument("--local", action="store_true", help=f"use {LOCAL} instead of the live feed")
    ap.add_argument("--domain")
    ap.add_argument("--status")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    feed = load(LOCAL if args.local else args.source)
    exps = feed["experiments"]
    if args.domain:
        exps = [e for e in exps if e["domain"] == args.domain]
    if args.status:
        exps = [e for e in exps if e["status"] == args.status]

    if args.json:
        json.dump(exps, sys.stdout, indent=1, ensure_ascii=False)
        print()
        return

    by_dom = collections.Counter(e["domain"] for e in exps)
    by_st = collections.Counter(e["status"] for e in exps)
    print(f"repo {feed.get('repo')}  updated {feed.get('updated')}  {len(exps)} experiments")
    print("domains:", ", ".join(f"{d} {n}" for d, n in by_dom.most_common()))
    print("status :", ", ".join(f"{s} {n}" for s, n in by_st.most_common()))
    for e in exps:
        print(f"  {e['id']:6s} [{e['status']:7s}] {e.get('metric', '')}")


if __name__ == "__main__":
    main()
