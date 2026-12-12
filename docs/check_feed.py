"""Validate the experiment feed and the repo's cross-references (stdlib only).

Checks, each with a clear failure message:
  1. feed.json parses and has the required top-level keys;
  2. every experiment has the required fields, a known status, a domain declared in
     `domains`, and an agent declared in `agents`;
  3. ids are unique and dates are YYYY-MM-DD;
  4. every referenced report file exists in docs/;
  5. the per-domain marginal sums to the number of experiments;
  6. the schema validates (when jsonschema is installed -- optional, not a dependency);
  7. every relative link in README.md points to a file that exists.

Usage: python docs/check_feed.py          (exit 1 on the first category that fails)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATUS = {"running", "done", "blocked", "queued"}
errors = []


def err(msg):
    errors.append(msg)


feed = json.load(open(os.path.join(HERE, "feed.json"), encoding="utf-8"))

for key in ("repo", "updated", "experiments"):
    if key not in feed:
        err(f"feed.json: missing top-level key {key!r}")

exps = feed["experiments"]
domains, agents = set(feed.get("domains", [])), {a["id"] for a in feed.get("agents", [])}
seen = set()
for e in exps:
    eid = e.get("id", "?")
    for key in ("id", "title", "domain", "status"):
        if key not in e:
            err(f"{eid}: missing required field {key!r}")
    if eid in seen:
        err(f"{eid}: duplicate id")
    seen.add(eid)
    if e.get("status") not in STATUS:
        err(f"{eid}: unknown status {e.get('status')!r}")
    if e.get("domain") not in domains:
        err(f"{eid}: domain {e.get('domain')!r} not declared in `domains`")
    if e.get("agent") and e["agent"] not in agents:
        err(f"{eid}: agent {e['agent']!r} not declared in `agents`")
    if e.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", e["date"]):
        err(f"{eid}: date {e['date']!r} is not YYYY-MM-DD")
    if e.get("report") and not os.path.exists(os.path.join(HERE, e["report"])):
        err(f"{eid}: report {e['report']!r} does not exist in docs/")

by_domain = {}
for e in exps:
    by_domain[e.get("domain")] = by_domain.get(e.get("domain"), 0) + 1
if sum(by_domain.values()) != len(exps):
    err("marginal over domain does not sum to the number of experiments")

try:
    import jsonschema
    jsonschema.validate(feed, json.load(open(os.path.join(HERE, "feed.schema.json"), encoding="utf-8")))
except ImportError:
    print("jsonschema not installed: schema validation skipped (structural checks still ran)")
except Exception as exc:  # noqa: BLE001 - a schema violation is a finding
    err(f"schema validation failed: {exc}")

for target in re.findall(r"\]\(([^)#]+)\)", open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()):
    if "://" in target:
        continue
    if not os.path.exists(os.path.join(ROOT, target)):
        err(f"README.md: broken relative link {target!r}")

if errors:
    print(f"{len(errors)} problem(s):")
    for e in errors:
        print("  -", e)
    sys.exit(1)
print(f"feed ok: {len(exps)} experiments, {len(domains)} domains, {len(agents)} agents, "
      f"all reports and README links resolve")
