#!/usr/bin/env python3
"""Cross-repo ecosystem tooling for bahira/{SpearVM,brainlab,experiments,superspear}.

Stdlib only. Expects the four repos checked out side by side under --root
(default: the parent of this repository).

Subcommands (each writes a machine-readable report under docs/ecosystem/):
  manifest   repos, HEAD, size, languages, test/CI presence, cross-repo mentions  -> manifest.json
  links      broken relative markdown links and links between the repos            -> links.json
  claims     every sentence with a TRUE/FALSE/UNVERIFIABLE verdict or measured
             number+unit, indexed across repos with file:line                      -> claims.json, CLAIMS.md
  gaps       synergies missing: repos that never reference each other, repos
             without tests/CI/CHANGELOG/LICENSE, orphan docs                        -> gaps.json
  drift      sha256 fingerprint of every result artifact; diff against a baseline
             (--baseline FILE) to detect silently changed numbers                   -> fingerprint.json
  all        run everything

Exit code is 1 when `links` finds broken links or `drift` finds changed artifacts
(use --no-fail to always exit 0).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPOS = ["SpearVM", "brainlab", "experiments", "superspear"]
XENO13_REPOS = [
    "Vaektor", "experiments", "kernel-forge", "omega-inference",
    "xeno-arch", "xeno-db", "xeno-jepa", "xeno-kernel",
    "xeno-lang", "xeno-llamacpp", "xeno-osfs", "xeno-video",
    "xpv4-quantum-d128",
]
ACTIVE_REPOS = list(REPOS)
SKIP_DIRS = {".git", "node_modules", "target", "__pycache__", ".venv", "dist", "build", ".next"}
LANG = {".py": "Python", ".c": "C", ".h": "C", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript",
        ".mjs": "JavaScript", ".rs": "Rust", ".md": "Markdown", ".json": "JSON", ".yml": "YAML", ".yaml": "YAML"}
OUT = Path(__file__).resolve().parent.parent / "docs" / "ecosystem"


def files(repo: Path):
    for p in repo.rglob("*"):
        if p.is_file() and not (set(p.relative_to(repo).parts) & SKIP_DIRS):
            yield p


def git(repo: Path, *a):
    try:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def read(p: Path):
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {p}")


def mentions(repos):
    """repo A -> {repo B: count of textual references to B inside A's text files}."""
    m = {a: {b: 0 for b in REPOS if b != a} for a in repos}
    for a, root in repos.items():
        for p in files(root):
            if p.suffix.lower() not in (".md", ".py", ".ts", ".mjs", ".js", ".yml", ".json", ".toml", ".rs") or p.stat().st_size > 2_000_000:
                continue
            t = read(p).lower()
            for b in m[a]:
                m[a][b] += t.count(b.lower())
    return m


def cmd_manifest(repos, _a):
    out = {}
    for name, root in repos.items():
        langs, n = {}, 0
        for p in files(root):
            n += 1
            l = LANG.get(p.suffix.lower())
            if l:
                langs[l] = langs.get(l, 0) + 1
        out[name] = {
            "head": git(root, "rev-parse", "--short", "HEAD"),
            "last_commit": git(root, "log", "-1", "--format=%cI"),
            "files": n,
            "languages": langs,
            "has_tests": any(p.name.startswith(("test_", "tests_")) or ".test." in p.name or "tests" in p.parts for p in files(root)),
            "has_ci": (root / ".github" / "workflows").is_dir(),
            "has_license": any((root / x).exists() for x in ("LICENSE", "LICENSE.md")),
            "has_changelog": (root / "CHANGELOG.md").exists(),
        }
    out["_cross_mentions"] = mentions(repos)
    write("manifest.json", out)
    return 0


LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def cmd_links(repos, a):
    broken, cross = [], {}
    for name, root in repos.items():
        for p in files(root):
            if p.suffix.lower() != ".md":
                continue
            for i, line in enumerate(read(p).splitlines(), 1):
                for tgt in LINK.findall(line):
                    for other in REPOS:
                        if other != name and f"github.com/bahira/{other}" in tgt:
                            cross.setdefault(f"{name}->{other}", 0)
                            cross[f"{name}->{other}"] += 1
                    if re.match(r"^(https?:|mailto:|#|data:)", tgt):
                        continue
                    path = tgt.split("#")[0].split("?")[0].strip("<>")
                    if not path:
                        continue
                    dest = (root / path.lstrip("/")) if path.startswith("/") else (p.parent / path)
                    if not dest.exists():
                        broken.append({"repo": name, "file": str(p.relative_to(root)), "line": i, "target": tgt})
    write("links.json", {"broken": broken, "cross_links": cross})
    print(f"{len(broken)} broken relative links")
    return 1 if broken and not a.no_fail else 0


VERDICT = re.compile(r"\b(TRUE|FALSE|UNVERIFIABLE)\b")
MEASURED = re.compile(r"\b\d+(?:\.\d+)?\s?(?:x|×|%|ms|µs|us|ns|MB|GB|MiB|GiB|tok/s|GFLOPS|bit-exact)\b")


def cmd_claims(repos, _a):
    claims = []
    for name, root in repos.items():
        for p in files(root):
            if p.suffix.lower() != ".md" or p.stat().st_size > 1_000_000 or "ecosystem" in p.relative_to(root).parts:
                continue  # never index our own generated reports
            for i, line in enumerate(read(p).splitlines(), 1):
                s = line.strip()
                if not s or s.startswith(("```", "|---", "#")):
                    continue
                v = VERDICT.search(s)
                if v or (MEASURED.search(s) and ("measured" in s.lower() or "bit-exact" in s.lower())):
                    claims.append({"repo": name, "file": str(p.relative_to(root)), "line": i,
                                   "verdict": v.group(1) if v else "MEASURED", "text": s[:240]})
    write("claims.json", claims)
    by = {}
    for c in claims:
        by.setdefault(c["verdict"], []).append(c)
    md = ["# Cross-repo claims index", "", "Generated by `tools/ecosystem.py claims`. Do not edit.", "",
          "| verdict | count |", "|---|---|"] + [f"| {k} | {len(v)} |" for k, v in sorted(by.items())] + [""]
    for k in ("FALSE", "UNVERIFIABLE"):
        md += [f"## {k}", ""] + [f"- `{c['repo']}/{c['file']}:{c['line']}` — {c['text']}" for c in by.get(k, [])[:200]] + [""]
    write("CLAIMS.md", "\n".join(md))
    return 0


def cmd_gaps(repos, _a):
    gaps = []
    m = mentions(repos)
    for a_, row in m.items():
        for b, n in row.items():
            if n == 0:
                gaps.append({"kind": "no-reference", "detail": f"{a_} never mentions {b}"})
    for name, root in repos.items():
        for label, ok in (("CI workflow", (root / ".github" / "workflows").is_dir()),
                          ("LICENSE", any((root / x).exists() for x in ("LICENSE", "LICENSE.md"))),
                          ("CHANGELOG.md", (root / "CHANGELOG.md").exists()),
                          ("SYNERGIES.md", (root / "SYNERGIES.md").exists() or (root / "docs" / "SYNERGIES.md").exists()),
                          ("SECURITY.md", (root / "SECURITY.md").exists() or (root / ".github" / "SECURITY.md").exists())):
            if not ok:
                gaps.append({"kind": "missing", "detail": f"{name} has no {label}"})
        readme = read(root / "README.md") + read(root / "docs" / "INDEX.md")
        for d in sorted((root / "docs").glob("*.md")) if (root / "docs").is_dir() else []:
            if d.name not in readme and d.stem not in readme and d.name != "README.md":
                gaps.append({"kind": "orphan-doc", "detail": f"{name}/docs/{d.name} is not linked from README.md"})
    write("gaps.json", gaps)
    print(f"{len(gaps)} gaps")
    return 0


def artifact_files(repos):
    pats = {"brainlab": ["artifacts/*.json"], "experiments": ["docs/feed.json", "bench/**/*.json", "science/**/*.json"],
            "superspear": ["spear-hall-of-fame.json", "*-results.json"], "SpearVM": ["docs/bench/**/*.json"]}
    for name, root in repos.items():
        for pat in pats.get(name, []):
            for p in sorted(root.glob(pat)):
                if p.is_file():
                    yield name, p


def volatile(o):
    """drop timestamps/updated fields so re-runs of the same numbers hash equal."""
    if isinstance(o, dict):
        return {k: volatile(v) for k, v in o.items() if k not in ("timestamp", "updated", "generated", "git_head", "generatedAt")}
    if isinstance(o, list):
        return [volatile(v) for v in o]
    return o


def cmd_drift(repos, a):
    fp = {}
    for name, p in artifact_files(repos):
        try:
            canon = json.dumps(volatile(json.loads(read(p))), sort_keys=True)
        except json.JSONDecodeError:
            canon = read(p)
        fp[f"{name}/{p.relative_to(repos[name])}"] = hashlib.sha256(canon.encode()).hexdigest()
    write("fingerprint.json", fp)
    if not a.baseline:
        print(f"{len(fp)} artifacts fingerprinted (no baseline given)")
        return 0
    base = json.loads(Path(a.baseline).read_text())
    changed = sorted(k for k in fp if k in base and fp[k] != base[k])
    added, removed = sorted(set(fp) - set(base)), sorted(set(base) - set(fp))
    print(f"changed={len(changed)} added={len(added)} removed={len(removed)}")
    for k in changed:
        print("  CHANGED", k)
    return 1 if changed and not a.no_fail else 0


BENCH_WORKFLOWS = ("bench.yml", "benchmarks.yml", "ecosystem-synergy-bench.yml", "ecosystem-bench.yml")


def cmd_bench_audit(repos, a):
    audit = {}
    ok_sl = ok_mit = ok_bench = 0
    for name, root in sorted(repos.items()):
        wf_dir = root / ".github" / "workflows"
        has_sl = (wf_dir / "shift-left.yml").is_file()
        bench_wfs = sorted(f.name for f in wf_dir.glob("*.yml") if f.name in BENCH_WORKFLOWS) if wf_dir.is_dir() else []
        lic_text = read(root / "LICENSE")
        has_mit = "MIT License" in lic_text or "Permission is hereby granted, free of charge" in lic_text
        ok_sl += int(has_sl)
        ok_mit += int(has_mit)
        ok_bench += int(bool(bench_wfs))
        audit[name] = {
            "head": git(root, "rev-parse", "--short", "HEAD"),
            "mit_license": has_mit,
            "shift_left_gate": has_sl,
            "bench_workflows": bench_wfs,
        }
    merged_benches = {}
    if getattr(a, "bench_dir", None):
        bd = Path(a.bench_dir)
        if bd.is_dir():
            for jf in sorted(bd.glob("*.json")):
                try:
                    merged_benches[jf.stem] = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    pass
    report = {
        "profile": a.profile,
        "repo_count": len(repos),
        "mit_count": ok_mit,
        "shift_left_count": ok_sl,
        "bench_workflow_count": ok_bench,
        "repos": audit,
        "benchmarks": merged_benches,
    }
    write("benchmarks.json", report)
    md = [
        f"### XENO Ecosystem Benchmark & Governance Audit (`{a.profile}`: {len(repos)} repos)",
        "",
        f"- **MIT License:** `{ok_mit}/{len(repos)}`",
        f"- **Shift-Left Gate:** `{ok_sl}/{len(repos)}`",
        f"- **CI Benchmark Workflow:** `{ok_bench}/{len(repos)}`",
        "",
        "| Repo | HEAD | MIT | Shift-Left | Bench Workflow(s) |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for name, info in audit.items():
        wfs = ", ".join(f"`{w}`" for w in info["bench_workflows"]) or "MISSING"
        md.append(f"| `{name}` | `{info['head']}` | {'PASS' if info['mit_license'] else 'FAIL'} | {'PASS' if info['shift_left_gate'] else 'FAIL'} | {wfs} |")
    write("BENCHMARKS.md", "\n".join(md) + "\n")
    print(f"audit: {ok_mit}/{len(repos)} MIT, {ok_sl}/{len(repos)} Shift-Left, {ok_bench}/{len(repos)} bench CI")
    return 0


def cmd_headers_sync(repos, a):
    """Verify canonical cross-repo shared header hashes and algebraic constants (NS-03)."""
    root_dir = a.root
    checks = []
    # 1. kernel-forge S1 SHA-256 == Vaektor/release/vaektor_s1_cert.h
    kf_dir = root_dir / "kernel-forge"
    vk_hdr = root_dir / "Vaektor" / "release" / "vaektor_s1_cert.h"
    if kf_dir.is_dir() and vk_hdr.is_file():
        r = subprocess.run(
            [sys.executable, "-c",
             f"import sys; sys.path.insert(0, {str(kf_dir)!r}); "
             "from kernelforge.c99_se3_export import render_vaektor_s1_header; "
             "print(render_vaektor_s1_header()[1])"],
            capture_output=True, text=True,
        )
        expected = r.stdout.strip() if r.returncode == 0 else ""
        m = re.search(r'KF_S1_CERT_SHA256\s+"([0-9a-f]{64})"', read(vk_hdr))
        actual = m.group(1) if m else ""
        ok = bool(expected) and expected == actual
        checks.append({"id": "s1_cert_sha256", "ok": ok, "expected": expected, "actual": actual})

    # 2. Castagnoli CRC32C polynomial 0x82F63B78u consistency across osfs/db/video
    crc_files = {
        "xeno-osfs": root_dir / "xeno-osfs" / "core" / "xeno_crc32c_heal.h",
        "xeno-db": root_dir / "xeno-db" / "suite" / "xenodb_omega.h",
        "xeno-video": root_dir / "xeno-video" / "video" / "xeno_video_lazarus.h",
    }
    crc_found = {}
    for rn, p in crc_files.items():
        if p.is_file():
            crc_found[rn] = "0x82F63B78u" in read(p)
    if crc_found:
        checks.append({"id": "crc32c_poly_0x82F63B78u", "ok": all(crc_found.values()), "repos": crc_found})

    # 3. xpv4-quantum-d128 <-> xeno-kernel B11 seed alignment
    xq = root_dir / "xpv4-quantum-d128" / "experiments" / "ising_zero_mat.c"
    xk = root_dir / "xeno-kernel" / "bench_bare_brain_host.c"
    if xq.is_file() and xk.is_file():
        seed_hex = "243F6A8885A308D3"
        xq_ok = seed_hex in read(xq).upper()
        xk_ok = seed_hex in read(xk).upper()
        checks.append({"id": "b11_ising_seed_parity", "ok": xq_ok and xk_ok, "xpv4_quantum": xq_ok, "xeno_kernel": xk_ok})

    all_ok = all(c["ok"] for c in checks) if checks else True
    write("headers_sync.json", {"ok": all_ok, "checks": checks})
    print(f"headers-sync: {sum(c['ok'] for c in checks)}/{len(checks)} checks PASS")
    return 0 if all_ok or a.no_fail else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["manifest", "links", "claims", "gaps", "drift", "bench-audit", "headers-sync", "all"])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--profile", choices=["legacy4", "xeno13"], default="legacy4")
    ap.add_argument("--bench-dir", type=Path, help="Optional directory of per-repo benchmark JSONs")
    ap.add_argument("--baseline")
    ap.add_argument("--no-fail", action="store_true")
    ap.add_argument("--out", type=Path, help="report directory (default docs/ecosystem)")
    a = ap.parse_args()
    global OUT, ACTIVE_REPOS, REPOS
    if a.out:
        OUT = a.out
    target = XENO13_REPOS if a.profile == "xeno13" else list(REPOS)
    ACTIVE_REPOS = target
    repos = {r: a.root / r for r in target if (a.root / r).is_dir()}
    if not repos:
        sys.exit(f"no repos found under {a.root}")
    cmds = {
        "manifest": cmd_manifest,
        "links": cmd_links,
        "claims": cmd_claims,
        "gaps": cmd_gaps,
        "drift": cmd_drift,
        "bench-audit": cmd_bench_audit,
        "headers-sync": cmd_headers_sync,
    }
    todo = list(cmds) if a.cmd == "all" else [a.cmd]
    rc = 0
    for c in todo:
        rc |= cmds[c](repos, a)
    return rc


if __name__ == "__main__":
    sys.exit(main())
