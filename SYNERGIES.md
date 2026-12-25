# Ecosystem synergies

## 13-Repo XENO Synergy Matrix (`MH-01` .. `MH-10`, 2026-12-25)

All 13 active repositories share: **MIT License (`13/13`)**, **Shift-Left Gate (`13/13`)**, and **automated GitHub Actions CI benchmark workflows (`13/13`)**.

| # | Synergy | Repos | Artifact / Oracle | CI Benchmark Workflow |
| :--- | :--- | :--- | :--- | :--- |
| MH-01 | **Certified SE(3) Header Export**: exact rational Bernstein hulls -> SHA-256 C99 header verified across 50k twists | `kernel-forge` → `Vaektor` | `kernelforge/c99_se3_export.py` → `release/vaektor_s1_cert.h` + `release/test_s1_synergy.c` | `kernel-forge/bench.yml`, `Vaektor/bench.yml` |
| MH-02 | **MIT Alignment & S3 SuperPage Bench**: SPDX MIT + hardened matrix CI + zero-false-prune `SuperPageRouter` | `omega-inference` | `benchmarks/synergy_superpage_bench.py` + `tests/test_synergy_invariants.py` | `omega-inference/benchmarks.yml` |
| MH-03 | **Lazarus Tile Store**: GF(2)^32 CRC32C 1..4B self-healing integrated into `PlatoTile` before certified Top-K | `xeno-db` × `xeno-osfs` | `suite/plato_lazarus_heal.h` + `suite/bench_ci.c` | `xeno-db/bench.yml` |
| MH-04 | **SO(3)-Equivariant Certified Rollout**: `S4` block-SO(3) invariance × `S5` rollout pruning × AVX2 `XPv4` world memory | `xeno-jepa` × `Vaektor` × `omega-inference` | `tools/bench_ci.py` + `tests/test_synergy_equivariance.py` | `xeno-jepa/bench.yml` |
| MH-05 | **Ternary & BF16 Codec Gate**: Shift-Left PR gate + Q6/Q8, T3 rANS, B243 5-trits/byte, BF16 plane-split SHA-256 | `xeno-llamacpp` × `xeno-lang` | `.github/workflows/shift-left.yml` + `tools/bench_ci.py` | `xeno-llamacpp/bench.yml` |
| MH-06 | **XVM-v6 & Zero-Import WASM**: `TCQ8`/`XBT1`/`XVM-CERT` + 16 MiB Lazarus heal + `B11`/`B12` & 12 zero-import WASM audit | `xeno-osfs` × `xeno-arch` | `xeno-osfs/tests/bench_ci.py`, `xeno-arch/tools/bench_ci.py` | `xeno-osfs/bench.yml`, `xeno-arch/bench.yml` |
| MH-07 | **Ring-0 UEFI vs V3 Ising Oracle**: freestanding `bare_brain_qt.h` math (`1e-16` rel err) vs `xpv4-quantum-d128` `NQ=18/20` | `xpv4-quantum-d128` × `xeno-kernel` | `xpv4-quantum-d128/tools/bench_ci.py`, `xeno-kernel/bench_bare_brain_host.c` | `xpv4-quantum-d128/bench.yml`, `xeno-kernel/bench.yml` |
| MH-08 | **XV-v2 & S6 Lazarus Video**: 20× `640×480` RGB exact lossless roundtrip + 6.6 GiB/s CRC32C + 4B burst heal + 5B reject | `xeno-video` × `xeno-osfs` | `video/bench_ci.c` | `xeno-video/bench.yml` |
| MH-09 | **Unifying XL Compiler Suite**: single `.xl` module emitting AVX-512/AVX2/NEON/WASM128 C99 + CUDA + WGSL | `xeno-lang` × (all) | `bench/ecosystem_synergy.xl` + `tools/bench_ecosystem_synergy.py` | `xeno-lang/ecosystem-synergy-bench.yml` |
| MH-10 | **13-Repo Ecosystem Control Plane**: Shift-Left `13/13`, `xeno13` manifest & `bench-audit`, live cross-repo CI sweep | `experiments` × (all 13) | `tools/ecosystem.py --profile xeno13` | `experiments/ecosystem-bench.yml` |

---

## Salvaged into Production Repos (`2026-12-25`)

| Source Experiment | Target Repo | Production Artifact | Verification |
| :--- | :--- | :--- | :--- |
| `P8` Procrustes fit (Higham polar) + boilerplate strip | `bahira/xeno-db` (`main`) | `suite/plato_db.h` (`plato_procrustes_fit`, `plato_strip_boilerplate_mean_pool`), `suite/test_plato_db.c` | `-O3 -DNDEBUG -Werror` + ASan/UBSan (`s=1.85000`, `orth_err=7.63e-15`, `adj=16/16`, `tail_trap=1.0000 → 0.0003`) |
| `J-52` `SHARP-P` exact spin-glass DOS | `bahira/xpv4-quantum-d128` (`main`) | `experiments/sharp_p_dos.c`, `Makefile` (`sharp-p`), `tests/test_project.py`, `results/sharp_p_dos.json` | `NHALF=10`, `2^20` states, `z_rel_diff=2.179e-16`, `S_beta0_err=0`, ASan/UBSan PASS |
| `M-17` AVX-512BW/VNNI `XPv4` + `I-09` election + `N-09` BF16 ratio model | `bahira/xeno` (`main`) | `core/xpv4/xeno_xpv4.{h,c}`, `tests/test_xpv4_simd_parity.c`, `xeno_py/xeno_py/ratio_model.py`, `tests/test_ratio_model.py` | Scalar/AVX2/AVX-512BW 4096/4096 `0` diffs + VNNI compile check; CTest `7/7`; pytest `4/4` (zero PyTorch) |
| `J-10` histogram softmax, `J-38` closed forms, `N-09` Top7 ratio, `P8` helpers, `I-09`/`N-06` regression | `bahira/SpearVM` (`master`) | `spur_math/histogram_softmax.py`, `spur_math/closed_forms.py`, `spur_math/bf16_codec.py`, `tests/test_experiments_salvage.py` | pytest `23/23` PASS |
| `M-25` repro-diff + `N-09` analytic BF16 ratio | `bahira/xeno-audit-cli` (`main`) | `xeno_audit.py` (`v0.4.0`: `--repro-diff`, `--rtol`, `--predict-bf16-ratio`), `tests/test_repro_diff.py` | pytest `11/11` PASS + `test_audit_budget.py` PASS |

---

## Legacy 4-Repo Pipeline (`SpearVM` / `brainlab` / `experiments` / `superspear`)

Four repositories, one pipeline: **superspear** *discovers* closed-form kernels, **SpearVM** *runs* them
on CPU, **brainlab** *measures* models honestly, **experiments** *publishes* every result.

```
superspear --(spear_champions.h)--> SpearVM --(artifacts)--> brainlab --(export_feed.py)--> experiments
     ^                                                                                          |
     +---------------------------- tools/ecosystem.py (links, claims, gaps, drift) <-----------+
```

| # | Synergy | Where |
|---|---|---|
| 1 | **Champions as C99**: every single-variable SPEAR champion becomes a valid, gcc-checked `static inline` function | `superspear/scripts/gen-spearvm-header.mjs`, `include/spear_champions.h` (vendored in SpearVM) |
| 2 | **Champions drift guard**: which evolved kernels SpearVM does not document or ship, and is the vendored header stale | `SpearVM/tools/champions_sync.py` |
| 3 | **brainlab -> dashboard bridge**: validated artifacts become feed-shaped entries (merge needs a declared `brainlab` agent in the feed) | `brainlab/export_feed.py` |
| 4 | **Ecosystem manifest**: HEAD, size, languages, tests/CI/license per repo plus cross-mentions | `experiments/tools/ecosystem.py manifest` |
| 5 | **Cross-repo link checker**: broken relative links and inter-repo links | `ecosystem.py links` |
| 6 | **Unified claims index**: every TRUE / FALSE / UNVERIFIABLE / measured claim with file:line | `ecosystem.py claims` -> `docs/ecosystem/CLAIMS.md` |
| 7 | **Gap finder**: repos that never reference each other, missing LICENSE/CHANGELOG/SECURITY/CI, orphan docs | `ecosystem.py gaps` |
| 8 | **Result drift fingerprint**: sha256 of every result artifact (timestamps stripped) diffed against a baseline | `ecosystem.py drift --baseline` |
| 9 | **Weekly ecosystem CI**: checks out all four repos, runs the tools, uploads reports, fails on broken links | `experiments/.github/workflows/ecosystem.yml` |
| 10 | **Shared governance**: LICENSE / CHANGELOG / SECURITY filled in where missing, this map linked from every README | each repo |
