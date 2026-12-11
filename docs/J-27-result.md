# J-27 result: CRISPR-Cas9 off-target partition function + single-SNP Dinkelbach

Reduced-scale, synthetic, numpy-only re-implementation of `J-27-spec.md` §3.
Script: `top10/j27_crispr.py`. Every number below is copied from one real run of
`python top10/j27_crispr.py` on this machine.

**Reduced scale (explicit):** the paper uses `N = 2^20 = 1,048,576` loci.
Here `M = 4096` (main setup, and metric (a)/(c)) and `M = 65536` (metric (b)).
Encoding is the paper's `L = 16` nt x 4 bases = `D = 64` (same dimensionality),
`beta = 18.0` (same). `w_p = 1 + 0.5*p/15` is **invented** (the paper gives no
`w_p`). `c0 = 1.0` is **chosen** (the spec/paper give no `c0`).

## Real output

```text
J-27 reduced-scale experiment -- synthetic, numpy only
beta=18.0  L=16  D=64  w_p=1+0.5*p/15 (invented)  prune<1e-16

[bound self-check] min over 200 sampled nodes of (bound - max leaf): -1.776e-15  -> VALID
[main guide] M=4096 guide=locus#2000 with 3 substitutions
  Z_bvh = 8.239752e+159   Z_brute = 8.239752e+159   rel_err = 5.683e-14
  A_on = 2.045667e+01   P_on = 0.500000
  leaves evaluated = 26/4096 = 0.0063

[metric (a)] max relative Z error over 5 random guides, M=4096:
  per-guide rel_err = 3.698e-16, 0.000e+00, 1.599e-16, 5.300e-16, 0.000e+00
  max = 5.300e-16   -> PASS (pass: <= 1e-12)

[metric (b)] fraction of leaves evaluated and ms/query:
  M=  4096: leaves=26/4096 (0.0063)  nodes_visited=3691  BVH 47.585 ms/query  | brute 0.801 ms  | rel_err=5.68e-14
  M= 65536: leaves=31/65536 (0.0005)  nodes_visited=46301  BVH 780.849 ms/query  | brute 32.841 ms  | rel_err=2.20e-14

[metric (c)] Dinkelbach on 1-SNP pair (WT=guide of locus#2000, SNP at p=8):
  c0 = 1.0 (chosen; not specified)
  lambda_k = 0.901264, 1.034588, 1.604444, 1.604444
  t_k      = 2000, 3958, 242, 242
  F(lambda_k) = 2.377e+01, 2.330e+00, 5.699e-01, 0.000e+00
  iterations = 4   -> PASS (<= 10)
  lambda_k non-decreasing: True
  F(lambda_k) non-increasing (measured): True
  Dinkelbach argmax t = 242   brute argmax t = 242   same: True
  Dinkelbach ratio = 1.604444   brute ratio = 1.604444   rel_diff = 0.00e+00
  A_mut = 1.604444  A_wt = 0.000000
  selectivity = exp(beta*dA) = 3486780731704.129883   brute exp(beta*dA) = 3486780731704.129883   rel_diff = 0.00e+00

Note: this tests BVH exactness/pruning and the Dinkelbach solver at reduced
scale.  It does NOT test 1M-scale timing or any biological number.
```

## Verdict per claim

| Claim / metric | Verdict | Evidence |
|---|---|---|
| Bound `sum_d q_d max_d` is a valid upper bound (`q >= 0`) | **reproduced** | self-check over 200 sampled nodes: min slack `-1.776e-15` (0 within float64 rounding) |
| (a) BVH reproduces the exact sum, max rel. error `<= 1e-12` over 5 random guides | **reproduced** | max `5.300e-16`; main guide `5.683e-14`; M=65536 `2.20e-14` |
| (b) Pruning evaluates only a fraction of leaves | **reproduced** | `26/4096 = 0.0063` at M=4096, `31/65536 = 0.0005` at M=65536 |
| (b) ... at lower wall-clock cost (`ms/query`) | **not reproduced** (at this scale/host) | BVH `47.585 ms` vs vectorized brute `0.801 ms` (M=4096); `780.849 ms` vs `32.841 ms` (M=65536). The leaf budget is tiny but the Python tree traversal dominates; the `O(M*D)` bound matmul is ~40 ms of the M=65536 query. Absolute times are host-specific and not comparable to the paper's C/AVX numbers. |
| (c) Dinkelbach iterations `<= 10` | **reproduced** | 4 iterations |
| (c) "contrast monotone non-decreasing" | **ambiguous / partially** | If contrast = `lambda_k`: non-decreasing (`True`). If contrast = `F(lambda_k) = max_t[f - lambda g]`: measured **non-increasing** (`23.77 -> 2.330 -> 0.5699 -> 0`), which is the mathematically expected behaviour (F is convex decreasing in lambda, hits 0 at the optimum). The spec's wording does not match `F`; it matches the ratio sequence. |
| (c) Dinkelbach optimum matches brute force | **reproduced** | argmax `t = 242` both; ratio `1.604444` both, rel. diff `0` |
| (c) final selectivity matches brute `exp(beta*dA)` | **reproduced** | `3.486780731704e12` both, rel. diff `0` (but see caveat: degenerate, not the paper's 47x) |

## Caveats on the reproduced numbers

- **Selectivity is degenerate.** With `c0 = 1.0`, the ratio maximiser is a locus
  (`t = 242`) whose WT affinity is `0` (`A_wt = 0`), so `exp(beta*dA) = 3.49e12`.
  That is a property of the small `c0`, not a biological selectivity, and is not
  comparable to the paper's `47.01x`. The solver is correct (matches brute
  force); the objective choice is what makes the number meaningless.
- **`P_on = 0.500000` is a definitional artefact,** not a reproduction of
  `0.8924`: `Z_off` as defined sums over *all* loci including the on-target one,
  so when the on-target term dominates, `P_on -> 0.5`. The paper's `0.8924 > 0.5`
  implies their `Z_off` excludes the on-target term (or a different `A_on`) --
  consistent with the inconsistency noted in spec §5.
- **Wall-clock is host-specific.** This machine shows very high per-call Python
  overhead (measured ~5 us for a `math.exp` call), which inflates the scalar
  traversal time. The leaf-fraction result is implementation-independent; the
  ms/query is not.
- `Z_bvh` and `Z_brute` agree to ~14 significant digits but not bit-for-bit: the
  `< 1e-16` prune threshold is a truncation, so the error is bounded by roughly
  (number of pruned leaves) x 1e-16, not exactly zero.

## What was NOT tested

- The paper's absolute numbers: `11.02 ms` query, `996.40 ms` index build,
  `P_on = 0.8924`, `47.01x` selectivity, `Aff(Mut) = 1.5017`,
  `Aff(WT) = 1.2878`.
- `N = 2^20` scale (ran `M = 4096` and `65536` only), AVX2/8-core kernels,
  memory layout.
- The paper's actual `w_p` (invented here), `c0` (chosen here), guide, genome,
  locus set, and the real pruning bound.
- ASAN/UBSAN cleanliness, return code, and the "zero index rebuild" claim
  (implementation-specific; here the index is simply reused across Dinkelbach
  iterations, which is a design fact, not a benchmark).
- Any biological conclusion.
