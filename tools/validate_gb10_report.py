#!/usr/bin/env python3
"""Validate schema and completeness of gb10_suite.json emitted by run_all_gb10.sh."""
from __future__ import annotations

import json
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("gb10_suite.json")
data = json.loads(p.read_text(encoding="utf-8"))
assert data.get("schema") == "xeno.gb10_suite/1.0"
assert data.get("repo_count", 0) >= 9
assert data.get("all_ok") is True
for e in data["entries"]:
    assert e["syntax_ok"] is True, f"syntax failed: {e}"
    assert len(e["scripts"]) >= 1, f"missing bench script in {e['repo']}"
    # kernel-forge emits its .cu dynamically via `python3 -m kernelforge.cuda_export`.
    assert e["cu_files"] >= 1 or e["repo"] == "kernel-forge", f"missing .cu in {e['repo']}"
print(f"GB10 SCHEMA PASS: {data['repo_count']} repos, dry_run={data['dry_run']}")
