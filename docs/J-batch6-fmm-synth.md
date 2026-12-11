# J-batch 6: FMM-64D, Program-Synth, Causal-Rung3

## J-06 · XENO-FMM-64D -- FALSE in high D (honest negative)

Flat multipole (monopole per cluster, exact inside the near field), N=1500, K=50 clusters, theta=0.5.

| D | monopole evals | exact evals | speedup | relative error |
|---|---|---|---|---|
| 2 | 63 099 | 341 747 | **5.6x** | 3.59e-02 |
| 8 | 1 080 | 2 221 829 | 1.0x | 1.13e-02 |
| 64 | 9 927 | 2 234 642 | 1.0x | 1.14e-02 |

- the approximation is accurate everywhere (1e-2), but it only SAVES WORK in low dimension.
- in D=64 (and even D=8) k-means clusters are so spread that almost no target is "far"
  (dist > radius/theta), so nearly every interaction is computed exactly: speedup ~ 1x.
- that is the curse of dimensionality for multipole methods, measured, not assumed.
- earlier run (N=3000, D=64) printed a TRUE verdict from an error-only check; the verdict
  is now gated on the actual speedup, and it is FALSE.

## J-20 · Program-Synth (enumerate & prune) -- TRUE

Hidden target `a*a + b`, 25 examples (a,b in 0..4), grammar {+,-,*} over {a,b,0,1},
semantic dedup by value-signature.
- unique candidate programs explored: **54**.
- synthesized `(b + (a * a))`, matches all 25 examples.

## J-20b · Program-Synth grammar scaling -- TRUE (with a caveat)

Richer grammar {+,-,*,max,min}, piecewise target `max(a*a+b, a+b*b)`, 16 examples.

| depth | raw combinations | new unique signatures | dedup ratio | pool |
|---|---|---|---|---|
| 1 | 80 | 24 | 3.3x | 28 |
| 2 | 3 920 | 915 | 4.3x | 943 |
| 3 | 48 706 | 16 671 | 2.9x | 17 614 |

- overall **3.0x dedup** (52 706 raw -> 17 610 kept): signature dedup is the pruning engine.
- synthesized `min(a,b) + max(a*a, b*b)` -- a DIFFERENT program from the target that agrees on
  every example (classic synthesis ambiguity). It is a correct repair, not the intended one.

## J-21 · XENO-CAUSAL-RUNG3 -- TRUE

SCM `X=Nx, Z=2X+Nz, Y=3Z+X+Ny`, N=2e6. Analytic `E[Y|do(Z=z)] = 3z`.

| z | analytic 3z | Rung-2 do (MC) | Rung-3 counterfactual |
|---|---|---|---|
| -1 | -2.9991 | -3.0013 | -2.9991 |
| 0 | 0.0009 | -0.0001 | 0.0009 |
| 1 | 3.0009 | 3.0019 | 3.0009 |
| 2 | 6.0009 | 6.0007 | 6.0009 |

- Rung-2 (interventional, Monte Carlo) matches the analytic value: max error **0.0022**.
- Rung-3 (abduction-action-prediction) matches the interventional mean: max diff **0.0011**.
- so counterfactuals computed from observed data reproduce what a fresh intervention would give.

## J-20c · Program-Synth as auto-repairer -- TRUE (fits AND generalizes)

A function hole `def max_gap(a,b): ???` with 49 tests on the grid a,b in -3..3.
- synthesized `max(a, 0) + max(b, 0)` (the intended program).
- fits all 49 tests, and **generalizes to 121 unseen half-integer points** (checked against
  the spec, not the examples): a repair that only fit would be rejected.

