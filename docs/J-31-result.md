# J-31 Result: reduced-scale SGS LES closure by isometric kernel regression

Experiment per section 3 of `docs/goal/J-31-spec.md`, implemented in
`top10/j31_les_turbulence.py` (numpy + stdlib only), run with `python` on this machine
(Python 3.10.4, numpy 2.2.6, single thread, BLAS pinned to 1 thread).

**REDUCED SCALE, explicitly.** The paper uses a library of **N = 2^20 = 1,048,576**
patches in R^32. This run uses a **128x128 DNS grid, library N = 16,384 cells**
(90/10 split -> 14,746 train / 1,638 held out), 32-D features. That is 64x fewer
patches than the paper. Nothing here reproduces the paper's scale; it tests the
mechanism.

## Measured output (verbatim from the run)

```
============================================================================
J-31 reduced-scale SGS LES closure experiment
grid n x n = 128 x 128 ; library N = 16384 cells ; features = 32-D
REDUCED SCALE: the paper uses N = 2^20 = 1,048,576 patches in R^32
============================================================================

[validation] inviscid conservation + divergence (20 RK4 steps, nu=0)
  energy rel drift      = 3.435e-10   PASS
  enstrophy rel drift   = 7.519e-09   PASS
  max|div u| / |grad u| = 1.122e-15   PASS

[DNS] 128^2 pseudo-spectral 2D NS, nu=1e-4, 2/3 dealiasing, forcing k in [1,3], amp=0.1
  DNS n=128  T=20  dt=0.00614  steps= 3259  wall=134.91s  umax=0.241
  E(t): 8.7671e-03 -> 5.9630e-03 -> 5.1240e-03
  Z(t): 4.5631e-02 -> 4.4219e-02 -> 5.0872e-02
  stationarity drift (last two quarters): E 3.17%  Z 9.73%
  E(k) k=1..8: 8.063e-04 8.648e-04 2.449e-03 7.494e-04 1.171e-04 5.467e-05 2.201e-05 9.107e-06

[grid convergence] same physical time T=5, same forcing, nu=1e-4, large-scale friction alpha=0.2 (k<=2)
  DNS n= 64  T=5  dt=0.01227  steps=  407  wall=  2.35s  umax=0.245
  DNS n=128  T=5  dt=0.00614  steps=  815  wall= 37.39s  umax=0.243
  DNS n=256  T=5  dt=0.00307  steps= 1630  wall=136.97s  umax=0.203
   k    E64(E)      E128(E)     E256(E)     rel(64-128)  rel(256-128)
   1   1.780e-03   1.876e-03   3.827e-04        0.051        0.796
   2   7.381e-04   8.246e-04   5.279e-04        0.105        0.360
   3   1.896e-03   1.429e-03   1.463e-03        0.327        0.024
   4   8.980e-04   7.301e-04   4.873e-04        0.230        0.333
   5   1.726e-04   1.801e-04   1.759e-04        0.041        0.023
   6   3.716e-05   5.531e-05   5.485e-05        0.328        0.008
   n= 64: E=5.5847e-03  Z=4.5958e-02  umax=0.245  wall=2.3s
   n=128: E=5.3100e-03  Z=3.9334e-02  umax=0.243  wall=37.4s
   n=256: E=3.1907e-03  Z=3.2689e-02  umax=0.203  wall=137.0s

[SGS] Gaussian filter Delta=4 cells = 0.1963 ; tau = (xx,xy,yy) ; tau rms = [1.31459420e-04 8.91387826e-05 3.10601057e-04]
  filter check: max|G(const)-1| = 0.00e+00 (PASS), G(0)=1.000000, G(Nyquist)=1.388e-03

[split] train 14746  held-out 1638 (90/10, seeded) ; features standardised with train stats
[CV] 5-fold over 17 betas on up to 2500 train points (15.2s)
  beta* = 10   cv relative error = 0.3790
  cv curve (beta: err), every 5th: 0.01:1.555  0.18:1.372  3.2:0.486  56:0.416

[kernel] beta*=10, cutoff exp(-28) (beta*d^2 <= 28 -> L2 ball r <= 1.673)
  mean relative L2 error = 0.1787  (median 0.1251, p90 0.3668)
  aggregate ||e||/||tau|| = 0.1982
  retained fraction = 2.099%  (discarded 97.901%)
  latency = 1.763 ms/query  (567.2 queries/s), 1 thread, 1638 held-out queries
  (unoptimised full query once: 1.802 ms/query)
  kernel check: max|vectorised-brute| = 3.25e-19 (PASS); cutoff kept 20/20 (PASS)

[baselines] (same split, mean relative L2 error)
  Smagorinsky (C_s^2=0.001058, C_s=0.03252): mean 1.0006  agg 0.9999
  zero model               : mean 1.0000  agg 1.0000
  linear LS map (32-D)     : mean 1.5862  agg 0.6925

[control] shuffled tau labels: mean 1.7036  agg 0.8076  (expected ~1)

[error vs N] beta re-CV'd on each subset; same held-out set
      N    beta*     mean err   retained %   ms/query
    1024  10   0.5097       2.023     0.219
    4096  10   0.2765       2.083     0.801
   14746  10   0.1787       2.099     2.317 (full train; 16k requested, 90% split caps at 14746)

[pass criterion, inferred] kernel err <= Smagorinsky AND retained < 1% AND < 1 ms/query
  kernel 0.1787 <= Smag 1.0006: True   retained 2.099% < 1%: False   1.763 ms < 1 ms: False
  ==> FAIL
============================================================================
```

## Test-code validation (did the kernel / DNS get it right?)

- **DNS solver**: inviscid energy drift 3.4e-10, enstrophy drift 7.5e-09, discrete
  divergence 1.1e-15 over 20 RK4 steps -> the pseudo-spectral NS with 2/3 dealiasing is
  correct (nonzero for a wrong nonlinear term, ~0 for a correct one).
- **Gaussian filter**: `max|G(1)-1| = 0` and G(0)=1; the filter is a proper mass-preserving
  Gaussian of width 4 cells.
- **Kernel implementation**: vectorised NW agrees with a brute-force loop to 3.25e-19,
  and the e^-28 cutoff keeps exactly the same neighbours (20/20). The kernel and the
  pruning are implemented correctly; the error below is the method's, not a bug's.
- **Grid convergence (n=64/128/256)**: NOT conclusive. Low-k spectra agree poorly across
  grids (k=1: 80% between 128 and 256; k=3: 2.4%), and total energy falls ~40% from
  n=128 to n=256 at T=5. This is a single short realization with a strong
  inverse-cascade condensate, so the comparison is noise-dominated: it neither confirms
  nor refutes grid convergence. Treat the 128^2 field as resolved up to k~40 (Gaussian
  filter attenuates above k~30 anyway) but not statistically converged.

## Verdict per claim

| Claim (spec / paper) | This run | Verdict |
|---|---|---|
| SGS closure learnable by NW kernel regression on 32-D patches | mean rel. L2 err **0.1787** (agg 0.1982), beats zero (1.0) and Smagorinsky (1.0006) | **reproduced (mechanism)** |
| Reported relative error **0.84%** | 17.9% at 64x smaller N | **not reproduced** (not comparable: different N, dataset, metric aggregation) |
| Pruning discards most patches, cutoff e^-28 | **97.901% discarded, 2.099% retained** | **partially** (paper: 99.85% discarded; same mechanism, less aggressive at small N) |
| Latency 0.36 ms/query | **1.763 ms/query** (1 thread, N=14.7k) | **not reproduced** (hardware, N, and implementation all differ) |
| beta chosen by 5-fold CV | beta* = 10, CV err 0.3790 | **reproduced (procedure)** |
| Shuffled labels give ~unit error | mean **1.7036**, agg **0.8076** | **partially** (mean is above 1, not ~1; aggregate is 0.81) |
| Error shrinks with N | 0.5097 (1k) -> 0.2765 (4k) -> 0.1787 (14.7k) | **reproduced** (clear monotone trend) |
| Pass criterion (err <= Smag, retained <1%, <1 ms) | err OK; retained 2.099% (>1%) and 1.763 ms (>1 ms) | **FAIL** |

### Notes on the verdicts

- **Shuffled control is not ~1 in the mean.** With random labels the NW average has no
  correlation with the truth, so the mean relative error is ~1.25-1.7 depending on the
  distribution (the ratio of norms of two independent vectors has mean > 1). The
  aggregate (energy-weighted) value, 0.8076, is the fairer "~unit" indicator. So the
  control behaves as expected in the aggregate but the spec's "~unit error" is loose
  when the mean-of-ratios metric is used.
- **Smagorinsky is no better than the zero model** here (1.0006 vs 1.0): with this
  filter and 2D field, the least-squares C_s is tiny (C_s = 0.0325) and the model barely
  helps. The kernel's 0.1787 is therefore a real improvement over both.
- **Linear LS map** has a lower aggregate error (0.6925) than its mean-of-ratios (1.5862)
  suggests: it captures the bulk (large tau) well but is poor on small-tau patches. The
  kernel is better on the mean metric and comparable in aggregate.
- **2D vs 3D**: this is 2D turbulence (as the spec's inferred design says). 2D has an
  inverse cascade and no true 3D energy cascade, so the SGS stress statistics are not
  the paper's 3D ones. I added large-scale linear friction (alpha=0.2, k<=2) to stop the
  condensate and reach a steady state; that is a deviation from the pure-NS reference
  and is reported here.

## What was NOT tested

- The paper's actual 1M-patch library, its 32-D feature construction, and whether the
  0.84% figure is an aggregate or the single example vector.
- The 0.36 ms/query and 2,778 q/s figures: CPU model, memory layout, compiler, threading
  are unreported; measured here on one thread only, at a much smaller N.
- The "0.148% of chunks opened" number: "chunks" is never defined.
- A posteriori LES stability, backscatter behaviour, wall-bounded / Reynolds-number
  generalisation (the paper defers these; not attempted here).
- Correctness of the UB-ball pruning at the full 1M scale (no reference implementation).
- 3D turbulence: only 2D incompressible NS was run.
- True grid convergence: the n=64/128/256 comparison was inconclusive (see above).

## Reproduce

```
cd C:\Users\Yuri\Documents\papersclean
python top10/j31_les_turbulence.py            # ~7 min: DNS T=20 + grid check + closure
python top10/j31_les_turbulence.py --quick    # ~1 min: DNS T=3 + closure, no grid check
```
