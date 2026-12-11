# J-batch: Blind-Isometry, Local KRR, Repulsive Ascent (verified)

Three corpus papers implemented and measured. Machine: i7-7660U. Every number from a real run.

## J-15 · XENO-BLIND-ISOMETRY -- TRUE (all 4 claims)
Real Qwen hidden states -> PCA 64D, N=1024, secret orthogonal R applied to keys+queries.
- argmax identical under rotation: **True** (matches paper: bit-for-bit retrieval).
- UB_ball shift: **2.89e-08 relative** on a 2.9e6 value -- mathematically invariant, fp64 noise only
  (paper reports exactly 0 on its integer path).
- UB_box (AABB) shift: **12.32** -- NOT invariant, as the paper says (axis-aligned box breaks under rotation).
- Procrustes recovery of R from (K, K~): **cos = 1.000000, ||R_rec-R|| = 4.96e-14** -- R fully recoverable,
  confirming the paper's security boundary: obfuscation, not encryption.

## J-14 · Repulsive Partition-Function Ascent -- TRUE (qualitative reproduced)
N=65536 stored points, D=64, 64 modes, beta=30, 18 repulsive steps from inside a cluster.
- nearest-neighbor distance: 0.6140 -> 1.0806 (**1.76x expansion**).
- log-density: +16.44 -> +4.72 (**drop -11.72**).
- monotone trajectory (probe flees to a void).
Paper (N=1M): 7.92x expansion, +9.13 -> -7.91. Same behaviour, smaller magnitude at N=65k.

## J-18 · Zero-Epoch Local Kernel Ridge Regression -- PARTIAL (KRR does NOT beat MLP here)
Smooth non-linear 4D target, 1500 train / 400 test.

| model | Test MSE |
|---|---|
| Local RBF KRR (best, gamma=0.5) | 0.2696 |
| Local RBF KRR (calibrated gamma, k=20, lam=0.1) | 2.32 |
| Nadaraya-Watson | 0.3186 - 0.9001 |
| Adam ReLU MLP | **0.00932** |

Local KRR beats Nadaraya-Watson (3.34x at gamma=0.5) but is **~29x worse than a well-trained MLP**
on this task -- the opposite of the paper's claim (KRR 6.9x better than MLP). Honest reading: local
KRR is highly sensitive to (k, lambda, gamma) and its advantage is task-specific (very local /
non-smooth targets, higher D), not universal. On a smooth 4D target a global MLP wins decisively.
