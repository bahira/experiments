# J-batch 4: TT-contraction, CP-tensor, subset-marginalization

## J-07 · Exact Bound-Pruned Tensor-Train Contraction -- TRUE (exact)
Order-6 tensor, physical dim 4 (4096 dense elements), TT-SVD then exact inner-product contraction.
- reconstruction max error: **2.40e-14**; inner product dense vs TT: |diff| = **3.20e-13** (exact).
- random tensor = full TT rank (4,16,64,16,4) -> TT storage 0.2x (NO win, honest).
- **low-rank(2) tensor: TT 80 vs dense 4096 = 51.2x smaller**, recon err 1.07e-14.
- bound-pruning (tol 1e-12..1e-3) respects the bound (error stays ~1e-14).
Reading: TT contraction is exact; TT compresses structured tensors massively and does nothing on
full-rank random ones -- the expected, honest picture.

## J-11 · Greedy Rank-1 CP Tensor Pursuit -- TRUE (monotone) but suboptimal
3D tensor 8x8x8. Greedy rank-1 deflation vs HOSVD (Tucker) truncation.

| R | greedy CP err | HOSVD err |
|---|---|---|
| 1 | 0.949 | 0.995 |
| 4 | 0.825 | 0.812 |
| 8 | 0.684 | 0.000 |
| 10 | 0.613 | 0.000 |

- greedy error decreases **monotonically** (0.95 -> 0.61).
- HOSVD is **exact at R=8** (full multilinear rank of an 8^3 tensor) while greedy is still 0.61 at R=10.
- So greedy CP is simple but far suboptimal vs HOSVD at matched rank (the printed "612M x" is a
  divide-by-~0 artifact -- the honest statement is just "greedy >> HOSVD error").

## J-08 · Arbitrary-Subset Marginalization over 1M -- TRUE
Joint over 20 binary variables, 2^20 = 1,048,576 entries. Marginal = sum over complement axes.

| kept subset | shape | exact vs brute | vectorized | brute force | speedup |
|---|---|---|---|---|---|
| [0,5,11,19] | 2^4 | True | 277 ms | 19800 ms | 71x |
| [3,7] | 2^2 | True | 4.7 ms | 15399 ms | 3257x |
| 9 even axes | 2^9 | True | 231 ms | 10443 ms | 45x |

- every marginal matches brute-force accumulation exactly; full marginal = 1.000000.
- vectorized contraction is 45x-3257x faster than the naive loop over 1M entries.
