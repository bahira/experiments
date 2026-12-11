"""Generate one report per workstream (W1..W6) by joining ISSUES.md with feed.json.

ISSUES.md gives each paper's workstream, verification target, feasibility and state;
feed.json gives the measured metric/detail for the ones that were run.
Output: docs/ws/W1.md .. W6.md. Reproducible -- re-run after any update.
"""
import json
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
issues_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    here, "..", "..", "roadmap", "ISSUES.md")

rows = []
for line in open(issues_path, encoding="utf-8"):
    m = re.match(r"\|\s*(J-\d+)\s*\|", line)
    if not m:
        continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    rows.append(dict(id=c[0], paper=c[1], ws=c[2], prio=c[3],
                     check=c[4], feas=c[5], state=c[6]))

feed = {e["id"]: e for e in
        json.load(open(os.path.join(here, "feed.json"), encoding="utf-8"))["experiments"]}

WS_TITLES = {
    "W1": "Cœur compression & attention",
    "W2": "Retrieval exact à grande échelle",
    "W3": "Géométrie & dimensions intrinsèques",
    "W4": "Programme / causalité / DP / contrôle",
    "W5": "Sciences appliquées & physique",
    "W6": "Numérique & matériel",
}
FEAS = {"L": "faisable en local", "D": "besoin d'un dataset",
        "C": "besoin de compute", "S": "spec à lire", "D/C": "dataset ou compute"}

os.makedirs(os.path.join(here, "ws"), exist_ok=True)
for ws in sorted(WS_TITLES):
    items = [r for r in rows if r["ws"] == ws]
    done = [r for r in items if r["state"].startswith("**M")]
    L = [f"# {ws} · {WS_TITLES[ws]}", "",
         f"_{len(items)} papiers · {len(done)} mesurés · généré depuis ISSUES.md + feed.json_", ""]
    for r in sorted(items, key=lambda x: x["id"]):
        e = feed.get(r["id"])
        L.append(f"## {r['id']} · {r['paper']}")
        L.append(f"- **état :** {r['state']}")
        L.append(f"- **vérification :** {r['check']}")
        if e:
            if e.get("metric"):
                L.append(f"- **mesuré :** `{e['metric']}`")
            if e.get("detail"):
                L.append(f"- {e['detail']}")
            if e.get("report"):
                L.append(f"- rapport : `{e['report']}`")
        else:
            L.append(f"- non encore mesuré ({FEAS.get(r['feas'], r['feas'])})")
        L.append("")
    out = os.path.join(here, "ws", f"{ws}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print(f"wrote {out}: {len(items)} papers, {len(done)} measured")

unmatched = set(feed) - {r["id"] for r in rows}
print(f"feed entries with no ISSUES row: {sorted(unmatched) or 'none'}")
