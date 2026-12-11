"""Generate an SVG overview chart from feed.json: experiments per domain + status split.

Output: docs/assets/overview.svg  (dark theme matching the dashboard, no external deps).
"""
import json, os, collections

here = os.path.dirname(os.path.abspath(__file__))
feed = json.load(open(os.path.join(here, "feed.json"), encoding="utf-8"))
exps = feed["experiments"]

dom = collections.Counter(e["domain"] for e in exps)
st = collections.Counter(e["status"] for e in exps)
dom_sorted = dom.most_common()

W, H = 820, 420
pad = 30
CY, VI, GR, AM, RD, DIM, TXT = "#6ee7ff", "#a78bfa", "#34d399", "#fbbf24", "#f87171", "#8b91a7", "#e6e9f2"
STATUS_COL = {"done": GR, "running": AM, "blocked": RD, "queued": DIM}

# ---- left: domain bars ----
bars = []
maxv = max(v for _, v in dom_sorted)
bx0, by0, bwidth = 150, 90, 420
rowh = 26
for i, (d, v) in enumerate(dom_sorted):
    y = by0 + i * rowh
    w = int(bwidth * v / maxv)
    bars.append(f'<text x="140" y="{y+14}" text-anchor="end" fill="{TXT}" font-family="monospace" font-size="12">{d}</text>')
    bars.append(f'<rect x="{bx0}" y="{y+3}" width="{w}" height="16" rx="4" fill="url(#grad)"/>')
    bars.append(f'<text x="{bx0+w+8}" y="{y+15}" fill="{DIM}" font-family="monospace" font-size="11">{v}</text>')

# ---- right: status donut ----
cx, cy, r = 680, 150, 70
tot = sum(st.values())
a0 = -90.0
arcs = []
import math
for name, v in st.most_common():
    frac = v / tot
    a1 = a0 + frac * 360
    large = 1 if (a1 - a0) > 180 else 0
    x0 = cx + r * math.cos(math.radians(a0)); y0 = cy + r * math.sin(math.radians(a0))
    x1 = cx + r * math.cos(math.radians(a1)); y1 = cy + r * math.sin(math.radians(a1))
    arcs.append(f'<path d="M {cx} {cy} L {x0:.1f} {y0:.1f} A {r} {r} 0 {large} 1 {x1:.1f} {y1:.1f} Z" fill="{STATUS_COL.get(name,DIM)}" stroke="#0d0f16" stroke-width="2"/>')
    a0 = a1
    arcs.append(f'<rect x="770" y="{90+len(arcs)//1*0}" width="0" height="0"/>')
# legend
legend = []
for i, (name, v) in enumerate(st.most_common()):
    yy = 250 + i * 22
    legend.append(f'<rect x="620" y="{yy}" width="12" height="12" rx="3" fill="{STATUS_COL.get(name,DIM)}"/>')
    legend.append(f'<text x="640" y="{yy+11}" fill="{TXT}" font-family="monospace" font-size="12">{name} · {v}</text>')

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif">
<defs><linearGradient id="grad" x1="0" x2="1"><stop offset="0" stop-color="{CY}"/><stop offset="1" stop-color="{VI}"/></linearGradient></defs>
<rect width="{W}" height="{H}" fill="#0d0f16"/>
<text x="{pad}" y="40" fill="{TXT}" font-size="20" font-weight="700">experiments · measured corpus</text>
<text x="{pad}" y="62" fill="{DIM}" font-family="monospace" font-size="12">{len(exps)} experiments · {len(dom)} domains · bahira/experiments</text>
<text x="140" y="82" text-anchor="end" fill="{DIM}" font-family="monospace" font-size="11">DOMAIN</text>
{chr(10).join(bars)}
<text x="{cx}" y="{cy+5}" text-anchor="middle" fill="{TXT}" font-size="22" font-weight="700">{tot}</text>
{chr(10).join(arcs)}
{chr(10).join(legend)}
</svg>'''

outdir = os.path.join(here, "assets"); os.makedirs(outdir, exist_ok=True)
outp = os.path.join(outdir, "overview.svg")
open(outp, "w", encoding="utf-8").write(svg)
print("wrote", outp, f"({len(exps)} exps, {len(dom)} domains, status {dict(st)})")