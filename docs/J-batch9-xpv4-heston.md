# J-batch 9: XPv4 factorized evaluation (J-03), Heston audit (J-25)

## J-03 · XPv4-EXACT-FACTORIZED -- exactness TRUE, pruning NOT reproduced (stays P)

Bound-pruned attention vs brute force: T=65536 clustered keys, grouped in a BVH order,
delta=1e-4, sweep over dimension d and block size B.

| d | B | bound valid | blocks opened | rel error |
|---|---|---|---|---|
| 8 | 8 | True | 100.0% | 1.3e-14 |
| 8 | 64 | True | 100.0% | 1.3e-14 |
| 16 | 8 | True | 96.7% | 6.2e-07 |
| 16 | 64 | True | 100.0% | 1.6e-14 |
| 64 | 8 | True | 100.0% | 7.6e-15 |
| 64 | 64 | True | 100.0% | 7.6e-15 |

- the Cauchy-Schwarz block bound is valid everywhere, and the pruned evaluation is exact
  as delta -> 0 (1e-14): the factorized evaluation is correct.
- but at delta=1e-4 essentially nothing is pruned: the bound adds ~2.6 to every block
  score and its radius reaches 17 when a block straddles two clusters. The real XPv4 must
  prune on a tighter box bound with a score cutoff (delta_cut), not on an error bound --
  that mechanism is NOT reproduced here.
- status: P -- exactness verified, speedup mechanism not.

## J-25 · XENO-HESTON-COV -- TRUE (closed form vs MC + BS limit), bias below noise

- closed form 8.637773 vs Monte Carlo 8.669772 +- 0.018126 (+1.77 SE): consistent.
- BS limit: heston(xi~0) = 8.916030 vs Black-Scholes(sqrt(theta)) = 8.916037 (diff 7e-6).
- stochastic vol (xi=0.3, rho=-0.6) moves the price by -0.2783 vs flat-vol BS.
- discretization audit (n=400k, seed 7): steps 50/100/400/1600 -> -2.05/-1.84/-0.77/-1.61 SE,
  no monotone trend: the discretization bias is BELOW the MC noise (~0.018) and cannot be
  resolved at this sample size. The 1.77 SE agreement is not an accident of one step count.
