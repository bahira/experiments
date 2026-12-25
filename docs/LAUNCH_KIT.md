# XENO Ecosystem Launch Kit (`NS-10`)

Every claim below links to a public MIT repository and a verified GitHub Actions run (`13/13` GREEN). Negative results are explicitly kept.

---

## Article 1 (HN / Blog): *Solving `2^20` Exact Spin-Glass States in `0.11 ms` — Even Inside Ring-0 UEFI*

**Hook:** Most combinatorial solvers either blow up RAM (`O(2^N)`) or give up exactness. `xpv4-quantum-d128` keeps RAM `O(NQ)` and solves `NQ=20` (`1,048,576` states) exactly in `0.1104 ms` (`4,993.67×` vs brute force in CI run `51793970197`, `99.9847%` pruned) with a certified Edmundson-Madansky free-energy bracket `THERMO_CERTIFIED(ε ≤ 0.01)` (`hit=1`, `bracket_ok=1`, `bound_viol=0`).

Then we ported the same math into **`xeno-kernel/bare_brain_qt.h`** — Ring-0 UEFI, zero OS, zero libc, zero libm:
- `bb_exp` max rel err vs `libm`: `3.140e-16`
- `bb_log` max rel err: `8.076e-16`
- `bb_sqrt` max rel err: `2.220e-16`
- `B11` `NQ=14/16` exact (`99.80%` / `99.37%` pruned)
- `B12 OMEGA-BOLTZMANN` zero-MCMC i.i.d. sampler (`91.43%` accept rate in `2.18 ms`, CI `51793975184`)

**Honest limit:** Diagonal/weak-coupling regimes prune dramatically; dense frustrated couplings shrink pruning toward exhaustive search while remaining exact.

---

## Article 2 (r/LocalLLaMA): *XENO-LAZARUS: Algebraic GF(2)³² Self-Healing Across VFS, OLAP, and Lossless Video*

**Hook:** Checksums usually stop at detection. Using the reflected Castagnoli CRC32C polynomial (`0x82F63B78u`), the zero-byte transition matrix $S^d$ over $\mathrm{GF}(2)^{32}$ lets us **algebraically solve and restore up to 4 corrupted bytes in-place** (`memcmp == 0`, `PSNR = ∞`):
- **`xeno-osfs`**: `16 MiB` 4-byte heal (`0-bit diff`) + MITM `256^4` (`4.29×10^9` combos) in `3.16 ms` (`51794013104`)
- **`xeno-db`**: `PLATO-DB` tile store (`99.22%` pruned, exact match) heals `20/20` 4-byte bursts (`732 µs` avg, `51793947625`)
- **`xeno-video`**: `XV-v2` lossless RGB (`0.14%` UI ratio, `146.5 MiB/s` enc) + `7,220.26 MiB/s` CRC32C + `0.143 ms` 4-byte burst heal (`51793979539`)

**Honest limit:** Beyond 4 corrupted bytes the system is underdetermined and rejects cleanly instead of silently fabricating bytes.

---

## Article 3 (Systems / Compilers): *One `.xl` Source + Exact-Rational Lean 4 Proofs → C99, AVX-512, CUDA, WGSL, and 0-Import WASM*

**Hook:** `xeno-lang` compiles statically shaped kernels to C99 (`AVX-512`/`AVX2`/`NEON`/`WASM128`), CUDA (including 2-pass cross-block `sum`/`prod`/`max`/`min`, `#38`), and WGSL (`#38`). Combined with `kernel-forge`'s exact `Fraction` Bernstein convex-hull certificates (`exp`, `erf`, `log1p`, `sqrt1p`, `tanh`, `gelu`):
- `XL` synergy suite: `s1_se3` `57.03 ns` (`0.0` err), `dual_bound` `13.37 ns`, `b243_dot` `156.08 ns`, `xvm_lut` `251.36 ns`, CUDA `11,039 B` + WGSL `6,613 B` (`51793984742`)
- `kernel-forge` → `Vaektor` SHA-256 header: `50,000` SE(3) twists, `0` violations, `exp` `58.83 ns`, `log` `108.17 ns`, `jac` `89.36 ns` (`51793937530`)
- `omega-inference`: exact `Qwen2.5-0.5B` greedy head `22.4 ms/tok` (`7.09 tok/s`) vs float baseline `24.7 ms/tok` (`6.98 tok/s`), `8/8` CI matrix green (`51797096557`)

**Honest limits (kept on purpose):**
- `XPv4` dual-bound pruning drops to `0.00%` on isotropic uniform or Cauchy noise (exactness holds).
- `xeno-llamacpp` `Q6`/`Q8` block formats blow up perplexity (`14.86×`/`22.50×`) and are explicitly marked unusable for inference — unlike the lossless GGUF sidecar (`66.68%`, `sha256` identical) and `XENO_B2` ternary hook (`1.284×` pp16, `1.522×` tg8).

---

## Links
- Hub: `https://github.com/bahira/experiments`
- Flagship 1-command E2E: `python3 tools/flagship_e2e.py --root <parent>`
- All 13 MIT repos: `Vaektor`, `experiments`, `kernel-forge`, `omega-inference`, `xeno-arch`, `xeno-db`, `xeno-jepa`, `xeno-kernel`, `xeno-lang`, `xeno-llamacpp`, `xeno-osfs`, `xeno-video`, `xpv4-quantum-d128`.
