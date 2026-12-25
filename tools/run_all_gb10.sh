#!/usr/bin/env bash
# NS-07: Unified DGX Spark GB10 (sm_121) CUDA benchmark harness across the XENO ecosystem.
# Usage:
#   bash tools/run_all_gb10.sh --root /path/to/bahira --dry-run --out gb10_suite.json
#   bash tools/run_all_gb10.sh --root /path/to/bahira --out gb10_suite.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DRY_RUN=0
OUT="gb10_suite.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

REPOS=(Vaektor kernel-forge omega-inference xeno-arch xeno-db xeno-jepa xeno-llamacpp xeno-osfs xpv4-quantum-d128)
HAS_NVCC=0
command -v nvcc >/dev/null 2>&1 && HAS_NVCC=1

python3 - "$ROOT" "$DRY_RUN" "$HAS_NVCC" "$OUT" "${REPOS[@]}" <<'PY'
import json, subprocess, sys, time
from pathlib import Path

root = Path(sys.argv[1])
dry = bool(int(sys.argv[2]))
has_nvcc = bool(int(sys.argv[3]))
out = Path(sys.argv[4])
repos = sys.argv[5:]

entries = []
all_ok = True
for r in repos:
    rd = root / r
    scripts = sorted(rd.rglob("dgx_spark_bench.sh")) if rd.is_dir() else []
    cus = sorted(rd.rglob("*.cu")) if rd.is_dir() else []
    syntax_ok = True
    if scripts:
        for s in scripts:
            rc = subprocess.run(["bash", "-n", str(s)]).returncode
            if rc != 0:
                syntax_ok = False
    status = "missing"
    elapsed_ms = 0.0
    if not scripts:
        all_ok = False
    elif dry or not has_nvcc:
        status = "dry_run_ok" if syntax_ok else "syntax_fail"
        all_ok = all_ok and syntax_ok
    else:
        t0 = time.perf_counter()
        rc = subprocess.run(["bash", str(scripts[0])], cwd=rd).returncode
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = "pass" if rc == 0 else "fail"
        all_ok = all_ok and (rc == 0)
    entries.append({
        "repo": r,
        "scripts": [str(s.relative_to(root)) for s in scripts],
        "cu_files": len(cus),
        "syntax_ok": syntax_ok,
        "status": status,
        "elapsed_ms": elapsed_ms,
    })

report = {
    "schema": "xeno.gb10_suite/1.0",
    "dry_run": dry,
    "nvcc_available": has_nvcc,
    "repo_count": len(entries),
    "all_ok": all_ok,
    "entries": entries,
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
sys.exit(0 if all_ok else 1)
PY
