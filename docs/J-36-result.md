# J-36 result — XENO-HEAR-THE-DRUM, reduced-scale CPU experiment

Spec: `docs/goal/J-36-spec.md` (section 3). Paper: `pdf/XENO-HEAR-THE-DRUM.pdf`.
Script: `top10/j36_hear_the_drum.py` (numpy + stdlib only).
Command: `python top10\j36_hear_the_drum.py` (Windows, CPU, no GPU, no downloads).
Date: 2026-12-11.

## Scale actually tested (reduced, as the spec asks)

| quantity | paper | this run |
|---|---|---|
| library size | N = 2^20 = 1,048,576 | **128** (8 shapes × 16 rotations) |
| eigenvalues per spectrum | 32 | **10** (first 16 solved, top 6 truncated) |
| solver | not given | 65×65 5-point Dirichlet Laplacian, `eigvalsh` |

So the library is 1/8192 of the paper's, and none of the paper's timing/index
claims are exercised here. Only the gauge claim is tested, as the spec states.

## Raw output of the run (verbatim)

```
=== J-36 reduced-scale experiment (numpy, CPU) ===
library            : 8 shapes x 16 rotations = 128 entries   (paper: N = 2^20 = 1,048,576)
grid               : 65x65 on [-1.4,1.4]^2, 5-point Dirichlet, eigvalsh
query              : a2=+0.0570 b2=-0.0310 a3=+0.0410 b3=+0.0260  (= entry 0)
query lambda true  : [+5.65121, +13.35609, +15.15240, +24.51004, +25.62176, +30.27402, +38.39420, +39.31558, +45.14834, +49.94640]
query lambda noisy : [+5.74583, +13.42489, +14.75342, +24.58517, +25.34497, +31.21713, +38.69559, +41.00997, +47.35139, +48.77488]
sigma              : 2.32723  (= 0.08 * mean(lambda_q))
posterior mass on the 16 query rotations: 0.112031
rotation check     : max_phi |l(phi)-l(0)|/l(0) = 1.2387 %   (< 2 %: PASS)
disk check         : lambda1 = 5.56678 vs Bessel 5.78319  (rel err 3.742 %)
oracle E (delta at entry 0)                : 0.000000e+00
extra: noise-only floor (synth from lambda_q): 1.093434
extra: perfect-gauge E (canonical query)   : 0.191700
top posterior entries (idx, weight, d^2): (95, 0.0100, 7.11), (87, 0.0100, 7.11), (91, 0.0100, 7.11), (83, 0.0100, 7.11), (80, 0.0098, 7.35), (84, 0.0098, 7.35)
d^2 of the 16 query rotations: min 9.88 median 10.90 max 12.60
E unconstrained (O(2)-averaged)            : 1.316639
E gauge-fixed (b2=0, a2>=0)                : 0.893904
ratio E_unconstrained / E_gauge-fixed      : 1.4729
posterior-mean coefficients unconstrained: [-0.00000, -0.00000, -0.00000, +0.00000]
posterior-mean coefficients gauge-fixed  : [+0.04696, -0.00000, +0.00000, -0.00000]
true coefficients              : [+0.05700, -0.03100, +0.04100, +0.02600]
(a2,b2) amplitude: true 0.06488 | unconstrained 0.00000 | gauge-fixed 0.04696
PASS criterion (E_unc > 2*E_g and E_g < 0.25): FAIL (1.3166 > 1.7878: False; 0.8939 < 0.25: False)
--- extra: 20 noise seeds (the spec fixes none) ---
E_unc      : median 1.3166  min 1.3166  max 1.3166
E_gauge    : median 0.8939  min 0.8519  max 0.9154
ratio      : median 1.4729  min 1.4384  max 1.5456
mass_orbit : median 0.1406  min 0.0340  max 0.2288
passes E_unc>2E_g: 0/20;  passes E_g<0.25: 0/20;  passes both: 0/20
```

## Verdict per claim

- **"Averaging over the unconstrained O(2) orbit cancels the coefficients toward zero"** →
  **REPRODUCED** (at reduced scale). The unconstrained posterior mean is
  `[0, 0, 0, 0]` to 5 decimals, i.e. amplitude 0.00000 against a true
  (a2,b2) amplitude of 0.06488. The 16 equally spaced rotations average out
  exactly; this is the mechanism the spec describes.
- **"Fix the canonical gauge (b2=0, a2≥0) before averaging to recover the
  coefficients"** → **PARTIALLY REPRODUCED**. The gauge does what it says
  (asserted in code: every entry has b2=0, a2≥0) and recovers a2 = 0.04696
  (72% of the 0.06488 amplitude), but a3 and b3 average to 0. Reason: the
  posterior mass on the 16 true rotations is only 0.112 (0.034–0.229 over 20
  seeds), because at 5% spectral noise the 112 decoy entries are as close to
  the noisy query as the true shape is (decoy d² = 7.11 vs true-orbit
  d² = 9.88–12.60). The decoys' canonical phases are random, so the 3-fold
  coefficients still cancel.
- **Pass criterion `E_unconstrained > 2·E_gauge-fixed` and `E_gauge-fixed < 0.25`** →
  **NOT REPRODUCED**. Single spec-style run: E_unc = 1.3166, E_g = 0.8939,
  ratio 1.47 (< 2), E_g > 0.25. Over 20 noise seeds (the spec fixes no seed):
  0/20 pass the ratio, 0/20 pass E_g < 0.25, 0/20 pass both. E_unc is constant
  at 1.3166 because the unconstrained mean shape is essentially the disk for
  every seed. E_g ranges 0.852–0.915.
- **Rotation check `max_φ |λ(φ)-λ(0)|/λ(0) < 2%`** → **REPRODUCED** at the
  solver level: 1.2387% (Cartesian staircase tolerance).
- **"Oracle posterior (delta at entry 0) gives the noise floor"** →
  **degenerate here**: E_oracle = 0 exactly, because the spec sets query =
  entry 0, so the oracle reconstructs the true shape bit-for-bit. It carries
  no information as a floor. The meaningful noise-only floor (synthesis
  directly from the noisy λq) is E = 1.093.
- **Paper values −0.0891 (O(2)-averaged) vs −0.1311 (gauge fixed)** →
  **NOT TESTED**: the spec says the averaged quantity is unnamed, and it is
  not the same statistic as the coefficient/audio error measured here.

## Why the pass criterion fails (diagnosed, not assumed)

- The gauge itself is fine: reconstructing the query's own canonical shape
  (the gauge applied perfectly, with a delta posterior) gives E = 0.1917,
  which is below the 0.25 threshold. So the threshold is reachable.
- The failure is posterior ambiguity: with 5% noise on 10 eigenvalues,
  σ = 0.08·mean(λ) = 2.33, and the 8 library shapes are all mild
  perturbations from the same narrow coefficient range, so their spectra
  are separated by about the noise size. The noisy query happened to be
  closer to decoy shape 5 (entries 80–95, d² = 7.11) than to its own
  rotations (d² ≈ 10.9).
- The audio metric is extremely sensitive to residual frequency error over
  0.5 s: even the exact noise realization on λq alone (no shape estimation)
  gives E = 1.093.

## Solver caveat (measured)

The 65×65 5-point Dirichlet solver gives λ1 = 5.56678 for the unit disk vs
the analytic 5.78319 (3.74% low). This is the expected first-order staircase
bias (effective boundary half a cell outside the mask), not a bug; rotation
*differences* are only 1.24%. Absolute eigenvalue magnitudes therefore carry
a ~4% discretisation bias, which is larger than the 2% rotation tolerance
and contributes to the audio error.

## What was NOT tested

- Timings 738.58 ms (index) / 1.89 ms (query), 13.098% of chunks opened,
  N_eff = 1701.1: no hardware, index format, N_eff definition or code given.
- The 2^20 library and 32 eigenvalues per spectrum (tested 128 entries, 10
  eigenvalues).
- The −0.0891 / −0.1311 amplitudes and the ASan/UBSan claim: no setup,
  statistic or source.
- γ = 1, β = 1500, "XPv4", the paper's noise level and its exact
  parameterization/prior.

## Implementation choices (documented)

- "query = entry 0" is read as: shape 0 is the given query, and its 16
  rotations are entries 0–15; shapes 1–7 are uniform in [−0.06, 0.06].
- The 128-point θ representation is not resampled: the same trigonometric
  polynomial is evaluated exactly at each grid point (`atan2`) when building
  the mask.
- RNG seeds: `SEED = 20261211` for the library, `SEED+1` for the spec run's
  noise, `SEED+1+s` for the 20-seed sweep.
- Audio: 4000 samples at 8 kHz (t = 0 to 0.5 s, endpoint excluded).
