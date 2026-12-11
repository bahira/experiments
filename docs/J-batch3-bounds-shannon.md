# J-batch 3: Dual-Bounds (TRUE), Shannon-RD (TRUE)

## J-04 · DUAL_BOUNDS_PAPER -- TRUE
D=64, chunk=256, 400 random trials. Lower bounds on the nearest distance must never exceed it.

| check | result |
|---|---|
| false negatives (bound > true min dist) AABB / ball / dual | **0 / 0 / 0** |
| dual bound mean slack (true - bound) | 8.75 (>=0 = valid) |
| dual bound tightness (mean bound/true) | 0.103 |
| ball bound shift under rotation R | **1.78e-15** (invariant) |
| AABB bound shift under rotation R | **0.337** (not invariant) |

Both bounds are valid (zero false negatives) and the ball bound is rotation-invariant while AABB
is not -- matching the paper. Tightness 0.10 confirms the paper's own honest note: naive chunk-level
pruning is loose on isotropic data. The residual-pursuit recovery part was not implemented.

## J-05 · XENO-SHANNON-RD -- TRUE
Gaussian source (sigma^2=1.0028), N=400000, Lloyd-Max quantizer at b bits.

| bits | D_emp | H(rate) | R(D) bound | gap |
|---|---|---|---|---|
| 1 | 0.3638 | 1.0000 | 0.7314 | +0.269 |
| 3 | 0.0347 | 2.8359 | 2.4268 | +0.409 |
| 5 | 0.0039 | 4.9370 | 4.0108 | +0.926 |
| 8 | 0.0003 | 7.9906 | 5.9285 | +2.062 |

- Points below the Shannon bound: **0** -- every empirical (rate, distortion) point respects
  R(D)=0.5 log2(sigma^2/D). You cannot beat Shannon (verified, not assumed).
- Mean rate gap **+0.845 bits**: scalar quantization is suboptimal vs the exact vector RD, as expected.
- Verdict: TRUE -- empirical RD curve sits above the exact bound with a measured gap.

## J-35 · XENO-KNOT-B3 -- TRUE (measurable core)
Fibonacci anyon B3 braiding (F, R from golden ratio), 2D fusion space.
- (a) power-trace conjugacy invariance: max|Tr(U^m)-Tr(V^m)| = **4.58e-16** (invariant under basis change).
- (b) 2000 random length-8 braids -> **57 distinct** power-trace spectra (classifies, but coarsely for a 2D rep).
- (c) best T-gate fidelity by braid length (random search): L4 0.9455, L12 0.9889, **L16 0.9969**, then plateau.
  The exact 0.998986 at L=24 (paper) needs its dedicated compiler; random search only shows the trend.
Verdict: power traces are valid conjugacy invariants and fidelity rises with braid length; exact compile not reproduced.
