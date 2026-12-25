#!/usr/bin/env python3
"""NS-01 Flagship 1-command E2E XENO ecosystem pipeline (6 stages, SHA-256 sealed receipt)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _run_json(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> dict:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    out = subprocess.run(cmd, cwd=cwd, env=full_env, check=True, capture_output=True, text=True).stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        dec = json.JSONDecoder()
        lines = out.splitlines()
        for idx, line in enumerate(lines):
            if line.startswith("{"):
                chunk = "\n".join(lines[idx:])
                try:
                    obj, _ = dec.raw_decode(chunk)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=Path("flagship_e2e.json"))
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()

    root = args.root.resolve()
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    stages: dict = {}
    t_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="xeno_flagship_") as td:
        tdir = Path(td)

        # Stage 1: kernel-forge -> Vaektor certified SE(3)
        t0 = time.perf_counter()
        hdr_out = tdir / "vaektor_s1_cert.h"
        kf_meta = _run_json([sys.executable, "-m", "kernelforge.c99_se3_export", "--out", str(hdr_out)], cwd=root / "kernel-forge")
        vk_bin = tdir / "vaektor_s1"
        subprocess.run([cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-I", str(tdir),
                        str(root / "Vaektor/release/vaektor.c"),
                        str(root / "Vaektor/release/test_s1_synergy.c"),
                        "-lm", "-o", str(vk_bin)], check=True)
        vk = _run_json([str(vk_bin)])
        assert vk["s1_sha256"] == kf_meta["sha256"] and vk["violations"] == 0
        stages["stage1_cert_se3"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                     "sha256": kf_meta["sha256"][:16], "twists": vk["twists"],
                                     "exp_ns": vk["c99_exp_ns"], "log_ns": vk["c99_log_ns"]}

        # Stage 2: xeno-osfs x xeno-db Lazarus self-healing tile store
        t0 = time.perf_counter()
        db_bin = tdir / "xenodb_b"
        subprocess.run([cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
                        str(root / "xeno-db/suite/bench_ci.c"), "-lm", "-o", str(db_bin)], check=True)
        db = _run_json([str(db_bin)])
        assert db["s8_exact"] == 1 and db["lazarus_healed"] == db["lazarus_trials"]
        stages["stage2_lazarus_db"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                       "s7_prune_pct": db["s7_prune_pct"], "s8_prune_pct": db["s8_prune_pct"],
                                       "healed": f"{db['lazarus_healed']}/{db['lazarus_trials']}"}

        # Stage 3: omega-inference S3 SuperPage exact routing
        t0 = time.perf_counter()
        om = _run_json([sys.executable, str(root / "omega-inference/benchmarks/synergy_superpage_bench.py")],
                       env={"PYTHONPATH": str(root / "omega-inference/src")})
        assert om["superpage_s3"]["clustered"]["exact_match"] is True
        stages["stage3_omega_s3"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                     "prune_pct": om["superpage_s3"]["clustered"]["prune_pct"],
                                     "draws_per_s": om["certify_and_sample"]["envelope_sample"]["draws_per_s"]}

        # Stage 4: xeno-lang unifying compiler (C99 + CUDA + WGSL)
        t0 = time.perf_counter()
        xl = _run_json([sys.executable, str(root / "xeno-lang/tools/bench_ecosystem_synergy.py")])
        assert xl["c99"]["ok"] == 1 and xl["gpu_codegen"]["ok"] is True
        stages["stage4_xl_multitarget"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                           "se3_ns": xl["c99"]["se3_ns"],
                                           "dual_bound_ns": xl["c99"]["dual_bound_ns"],
                                           "cuda_bytes": xl["gpu_codegen"]["cuda_bytes"],
                                           "wgsl_bytes": xl["gpu_codegen"]["wgsl_bytes"]}

        # Stage 5: xpv4-quantum-d128 x xeno-kernel Ring-0 UEFI Ising oracle
        t0 = time.perf_counter()
        xk_bin = tdir / "xkernel_b"
        subprocess.run([cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
                        str(root / "xeno-kernel/bench_bare_brain_host.c"), "-lm", "-o", str(xk_bin)], check=True)
        xk = _run_json([str(xk_bin)])
        xq = _run_json([sys.executable, str(root / "xpv4-quantum-d128/tools/bench_ci.py")])
        assert xk["ok"] == 1 and xq["ising_zeromat_nq20"]["hit"] == 1
        stages["stage5_quantum_ring0"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                          "nq20_speedup_x": xq["ising_zeromat_nq20"]["speedup_ground"],
                                          "ring0_exp_rel": xk["math_exp_rel"],
                                          "b12_accept_rate": xk["b12_accept_rate"]}

        # Stage 6: xeno-video x xeno-jepa lossless heal + SO(3) certified rollout
        t0 = time.perf_counter()
        xv_bin = tdir / "xvideo_b"
        subprocess.run([cc, "-std=gnu99", "-O3", "-mavx2", "-mbmi2", "-mfma",
                        "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-Wno-array-bounds",
                        "-I", str(root / "xeno-video/video"),
                        str(root / "xeno-video/video/bench_ci.c"), "-lm", "-o", str(xv_bin)], check=True)
        xv = _run_json([str(xv_bin)])
        jp = _run_json([sys.executable, str(root / "xeno-jepa/tools/bench_ci.py")])
        assert xv["mismatches"] == 0 and jp["s4_so3_equivariance"]["exact_top1_match"] == 32
        stages["stage6_video_jepa"] = {"ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1),
                                       "video_ratio_pct": xv["ratio_pct"],
                                       "crc_mib_s": xv["lazarus_crc_mib_s"],
                                       "s4_top1_match": jp["s4_so3_equivariance"]["exact_top1_match"],
                                       "s5_pruned_pct": jp["s5_certified_rollout"]["pruned_pct"]}

    payload = {
        "schema": "xeno.flagship_e2e/1.0",
        "all_ok": all(s["ok"] for s in stages.values()),
        "total_ms": round((time.perf_counter() - t_all) * 1000, 1),
        "stages": stages,
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        f"### XENO Flagship E2E Receipt (`{payload['sha256'][:16]}...`, `{payload['total_ms']} ms`)",
        "",
        "| Stage | Pipeline | Status | Key Metrics |",
        "| :--- | :--- | :---: | :--- |",
        f"| 1 | `kernel-forge` → `Vaektor` S1 | PASS | `{stages['stage1_cert_se3']['twists']}` twists, `exp={stages['stage1_cert_se3']['exp_ns']}ns` |",
        f"| 2 | `xeno-osfs` × `xeno-db` Lazarus | PASS | S7 `{stages['stage2_lazarus_db']['s7_prune_pct']}%`, S8 `{stages['stage2_lazarus_db']['s8_prune_pct']}%`, heal `{stages['stage2_lazarus_db']['healed']}` |",
        f"| 3 | `omega-inference` S3 | PASS | `{stages['stage3_omega_s3']['prune_pct']}%` pruned, `{stages['stage3_omega_s3']['draws_per_s']}` draws/s |",
        f"| 4 | `xeno-lang` XL Multi-Target | PASS | `dual={stages['stage4_xl_multitarget']['dual_bound_ns']}ns`, CUDA `{stages['stage4_xl_multitarget']['cuda_bytes']}B`, WGSL `{stages['stage4_xl_multitarget']['wgsl_bytes']}B` |",
        f"| 5 | `xpv4-quantum` × `xeno-kernel` | PASS | NQ20 `{stages['stage5_quantum_ring0']['nq20_speedup_x']}x`, `bb_exp={stages['stage5_quantum_ring0']['ring0_exp_rel']:.2e}` |",
        f"| 6 | `xeno-video` × `xeno-jepa` | PASS | ratio `{stages['stage6_video_jepa']['video_ratio_pct']}%`, CRC `{stages['stage6_video_jepa']['crc_mib_s']} MiB/s`, S5 `{stages['stage6_video_jepa']['s5_pruned_pct']}%` |",
    ]
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
