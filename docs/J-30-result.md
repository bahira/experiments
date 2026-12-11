# J-30 Result: Reduced-Scale Exoplanet Transmission Retrieval

Spec: `docs/goal/J-30-spec.md`, section 3. Script: `top10/j30_exoplanet_retrieval.py`.
Command: `python top10/j30_exoplanet_retrieval.py`. numpy + stdlib only, CPU, no downloads.

## Scale (reduced, vs the paper)

| | this run | paper (J-30) |
|---|---|---|
| bands `d` | **32** | 64 |
| wavelength span | 0.60-5.30 um | 0.6-5.3 um |
| pre-indexed grid | **64x64 = 4096** | 2^20 = 1,048,576 |
| forward model | toy 3-Gaussian (spec) | real radiative transfer |
| masked channels | **4/32 = 12.5%** (indices 9-12) | 8/64 = 12.5% |

`logH2O` is not fixed by the spec (its grid is only `logCH4 x Teq`); it was set to
`-3.0` for both the truth and every grid/model point, so it is a fixed nuisance, not retrieved.

## Measured output (verbatim)

```
[check] vectorised A/B distances match direct loop: OK
[check] posterior mode == active-mask argmin: OK
[check] AABB lower bound <= exact distance on every tile (A and B): OK

d=32 bands, 0.60-5.30 um, sigma=0.05, logH2O=-3.0
masked indices [9, 10, 11, 12] (lam = [1.965, 2.116, 2.268, 2.419] um), 4/32 = 12.5% masked
grid 64x64 = 4096 spectra; spacing 0.0635 dex, 23.81 K

truth                 logCH4 = -2.100   Teq = 1250.0 K
posterior mean        logCH4 = -2.479   Teq = 1086.6 K
posterior std         logCH4 =  0.738   Teq =  408.7 K
MCMC mean (1e5)       logCH4 = -2.457   Teq = 1112.9 K   (accept 86%)
MCMC std              logCH4 =  0.734   Teq =  411.7 K

A zero-pad   logCH4 = -4.000   Teq = 500.0 K
  |Delta| vs posterior mean: 1.521 dex, 586.6 K
B active-mask logCH4 = -1.778   Teq = 500.0 K
  |Delta| vs posterior mean: 0.701 dex, 586.6 K

coverage (|estimate - posterior mean| <= n sigma):  1sigma [logCH4, Teq]  2sigma [logCH4, Teq]
  theta*        [True, True]  [True, True]
  A zero-pad    [False, False]  [False, True]
  B active-mask [True, False]  [True, True]

pruning proxy (8x8 tiles opened): A zero-pad 1/64 = 1.56%   B active-mask 3/64 = 4.69%   ratio A/B 0.33x
  tiles pruned at final best:      A 63/64 = 98.4%   B 61/64 = 95.3%

PASS CRITERION (mechanism, not paper numbers):
  A strongly biased (>=0.5 dex or >=200 K): YES
  B within 1 sigma for both params:         NO
  B opens fewer tiles than A:               NO
```

## Verdicts per claim

1. **Zero-pad query is strongly biased** -> **REPRODUCED.**
   A lands on the grid corner `(-4.0, 500 K)`, i.e. 1.521 dex and 586.6 K from the
   posterior mean (derived: 1.9 dex / 750 K from the truth itself), with 1-sigma
   coverage `[False, False]`. It is pulled to the lowest abundance, the direction
   predicted by setting the masked channels to 0 (all models have flux > 0 there).

2. **Active-mask query removes the bias (within 1 sigma)** -> **PARTIALLY.**
   `logCH4 = -1.778` is within 1 sigma (Delta 0.701 dex < 0.738). `Teq = 500 K`
   sits on the grid boundary and is ~1.4 sigma from the mean (586.6 / 408.7), so it
   fails 1 sigma but passes 2 sigma. The active-mask posterior is very broad here
   (std 0.738 dex, 409 K) because all four channels across the CH4 core are masked
   and the Teq term only matters at the short-wavelength end.

3. **Active-mask opens fewer tiles (pruning proxy)** -> **NOT REPRODUCED** at this scale.
   A opens 1/64 tiles, B opens 3/64 (ratio 0.33x). Caveat on interpretation: the
   zero-padded query sits far outside the model manifold in the masked dims, so every
   AABB lower bound there carries a large near-constant offset and the boxes are
   *tight* - easy to prune, yet the answer is wrong. The pruning proxy does not track
   retrieval quality. With only 64 tiles the counts (1 vs 3) are also coarse.

4. **Exact brute-force posterior reference** -> **COMPUTED AND CROSS-CHECKED.**
   Grid posterior mean/std `(-2.479, 1086.6) / (0.738, 408.7)` agrees with a
   1e5-step continuous Metropolis chain `(-2.457, 1112.9) / (0.734, 411.7)`
   (86% acceptance). The grid posterior puts the truth within 1 sigma for both
   parameters (`[True, True]`), so the posterior itself is not pathologically off.

## Validation performed

- Vectorised A/B distances equal a direct per-point loop (5 random points each).
- Posterior mode equals the active-mask argmin.
- AABB lower bound <= exact in-tile distance on every one of the 64 tiles, for both
  the full-dim (A) and active-dim (B) trees (no false-negative pruning).
- Grid posterior vs continuous MCMC agreement (item 4 above).

## What was NOT tested

- The paper's real JWST spectrum, radiative-transfer model, molecular cross-sections,
  instrument response, or its 2^20 pre-indexed grid.
- The absolute values `-3.20 / -2.12`, `816 / 1253 K`, `+/-0.15`, `+/-40 K` - these need
  the paper's data and model.
- The XPv4 / dual-BVH data structure itself: only a flat grid with an 8x8-tile AABB
  branch-and-bound proxy was simulated, not a real hierarchical BVH.
- `1.26 ms` latency, `12.7x` and `14.77% -> 1.16%` chunk reduction, `4.23e-05 vs FP64
  oracle`, and ASan/UBSan cleanliness (the last is a C/C++ claim irrelevant to numpy).
- Retrieval of `logH2O` (held fixed), GPU execution, and any large-N scaling.
