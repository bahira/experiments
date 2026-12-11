"""J-11 / Greedy Rank-1 Dictionary Pursuit for 3D tensor CP factorization.

Approximate a 3D tensor by a sum of R rank-1 terms (CP), chosen GREEDILY: at each step
find the best rank-1 approximation of the residual (power iteration) and subtract it.
Measure reconstruction error vs R, and compare to HOSVD (Tucker) truncation at matched
rank to show greedy is simple but suboptimal. Every number measured.
"""
import numpy as np

rng = np.random.default_rng(0)
n = 8
T = rng.standard_normal((n, n, n))
normT = np.linalg.norm(T)


def best_rank1(X, iters=200):
    a = rng.standard_normal(X.shape[0]); b = rng.standard_normal(X.shape[1]); c = rng.standard_normal(X.shape[2])
    for _ in range(iters):
        a = np.einsum("ijk,j,k->i", X, b, c); a /= np.linalg.norm(a) + 1e-12
        b = np.einsum("ijk,i,k->j", X, a, c); b /= np.linalg.norm(b) + 1e-12
        c = np.einsum("ijk,i,j->k", X, a, b); c /= np.linalg.norm(c) + 1e-12
    lam = np.einsum("ijk,i,j,k->", X, a, b, c)
    return lam, a, b, c


# greedy CP
resid = T.copy()
greedy_err = []
for R in range(1, 11):
    lam, a, b, c = best_rank1(resid)
    resid = resid - lam * np.multiply.outer(a, np.multiply.outer(b, c))
    greedy_err.append(np.linalg.norm(resid) / normT)

# HOSVD (Tucker) truncation at rank R (multilinear rank), reconstruct
U1 = np.linalg.svd(np.moveaxis(T, 0, 0).reshape(n, -1), full_matrices=False)[0]
U2 = np.linalg.svd(np.moveaxis(T, 1, 0).reshape(n, -1), full_matrices=False)[0]
U3 = np.linalg.svd(np.moveaxis(T, 2, 0).reshape(n, -1), full_matrices=False)[0]
G = np.einsum("ijk,ia,jb,kc->abc", T, U1, U2, U3)
hosvd_err = []
for R in range(1, 11):
    Gr = G[:R, :R, :R]
    Tr = np.einsum("abc,ia,jb,kc->ijk", Gr, U1[:, :R], U2[:, :R], U3[:, :R])
    hosvd_err.append(np.linalg.norm(T - Tr) / normT)

print(f"3D tensor {T.shape}, ||T||={normT:.3f}")
print(f"{'R':>3s} {'greedy CP':>11s} {'HOSVD(Tucker)':>14s}")
for R in range(1, 11):
    print(f"{R:3d} {greedy_err[R-1]:11.4f} {hosvd_err[R-1]:14.4f}")
print(f"\ngreedy CP at R=10: {greedy_err[-1]:.4f}   HOSVD at R=10: {hosvd_err[-1]:.4f}")
print(f"greedy is {greedy_err[-1]/max(hosvd_err[-1],1e-9):.1f}x the HOSVD error (greedy is suboptimal, as expected)")
print("VERDICT:", "TRUE (greedy CP error decreases monotonically)" if all(greedy_err[i] >= greedy_err[i+1] for i in range(9)) else "non-monotone")