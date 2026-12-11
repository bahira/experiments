"""J-03 / XPv4-EXACT-FACTORIZED -- bound-pruned (factorized) attention vs brute force.

out = sum_t exp(s_t) v_t / Z with s_t = (q . k_t) / sqrt(d) (softmax attention).
Keys are grouped in blocks; for each block a Cauchy-Schwarz bound gives
    s_t <= (q.k_bar + ||q|| * max_t ||k_t - k_bar||) / sqrt(d)   for all t in the block
so a block whose whole contribution is provably below delta can be skipped.
We verify: (1) the bound is valid, (2) exactness as delta -> 0, (3) how many blocks
are opened -- swept over dimension d and block size B, because that is where the
bound is (or is not) tight enough to prune.
"""
import numpy as np

T = 65536


def run(d, B, delta=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    nblk = T // B
    q = rng.standard_normal(d)
    centers = rng.standard_normal((16, d)) * 4
    lab = rng.integers(0, 16, T)
    K = centers[lab] + rng.standard_normal((T, d))
    V = rng.standard_normal((T, d))
    order = np.argsort(lab)          # coherent blocks, as a BVH would group them
    K, V = K[order], V[order]

    s = (K @ q) / np.sqrt(d)
    w = np.exp(s - s.max())
    out = (w @ V) / w.sum()

    kbar = K.reshape(nblk, B, d).mean(1)
    rad = np.linalg.norm(K.reshape(nblk, B, d) - kbar[:, None, :], axis=2).max(1)
    smax = (kbar @ q + np.linalg.norm(q) * rad) / np.sqrt(d)
    valid = bool((smax >= s.reshape(nblk, B).max(1) - 1e-9).all())

    norm_v = np.linalg.norm(V.reshape(nblk, B, d), axis=2).sum(1)
    keep = np.exp(smax - s.max()) * (B + norm_v) > delta
    wb = np.exp(s.reshape(nblk, B) - s.max()) * keep[:, None]
    out_f = ((wb.reshape(-1)[:, None] * V).sum(0)) / wb.sum()
    err = np.linalg.norm(out_f - out) / np.linalg.norm(out)
    return valid, keep.mean(), err


print(f"{'d':>3s} {'B':>3s}  {'bound valid':>11s}  {'blocks opened':>13s}  {'rel error':>10s}")
for d in (8, 16, 64):
    for B in (8, 64):
        valid, frac, err = run(d, B)
        print(f"{d:3d} {B:3d}  {str(valid):>11s}  {100*frac:12.1f}%  {err:10.2e}")
