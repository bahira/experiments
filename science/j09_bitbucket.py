"""J-09 / XENO-100M-BITBUCKET -- exact continuous-query retrieval on bipolar 64-bit vectors.

score(q, x) = q . x with x in {+-1}^64. Blocks of 16 stored as AND/OR bitmasks and a
majority centroid + Hamming radius. Two exact upper bounds per block:
  UB_bitmask = q . k_opt,  k_opt = (q_pos & OR) | (~q_pos & AND)  (best reachable sign vector)
  UB_hamming = q . c + 2 * (sum of the RH largest |q_i|)
Exact argmax = descend blocks by min(UBs), stop when UB <= best. Gibbs logZ(beta) with the
opened/pruned masses and the error vs brute force. Brute force over all N is the reference.
Scope: N = 4M here (the paper runs 100.66M), clustered AND uniform data.
"""
import numpy as np

rng = np.random.default_rng(0)
d, N, C = 64, 4_000_000, 16
nblk = N // C
q = rng.standard_normal(d)
shifts = np.arange(d, dtype=np.uint64)
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def pack(bits):
    return (bits.astype(np.uint64) << shifts).sum(1)


def make_clustered():
    anchors = (rng.random((4096, d)) < 0.5).astype(np.uint8)
    bits = anchors[rng.integers(0, 4096, N)].copy()
    k = rng.integers(0, 6, N)                          # <= 5 flips
    pos = rng.integers(0, d, (N, 5))
    rank = np.argsort(rng.random((N, 5)), axis=1)
    keep = rank < k[:, None]
    rows = np.repeat(np.arange(N), 5)[keep.ravel()]
    cols = pos.ravel()[keep.ravel()]
    np.bitwise_xor.at(bits.reshape(-1), rows * d + cols, 1)
    return bits


def evaluate(bits, label):
    w = pack(bits)
    order = np.argsort(w)                    # MSD radix order: coherent chunks (the paper's key step)
    w, bits = w[order], bits[order]
    q_pos = pack(((q >= 0).astype(np.uint8))[None, :])[0]
    blk = w.reshape(nblk, C)
    AND = np.bitwise_and.reduce(blk, 1)
    OR = np.bitwise_or.reduce(blk, 1)
    k_opt = (q_pos & OR) | ((~q_pos & M64) & AND)
    unp = lambda m: (((m[:, None] >> shifts) & np.uint64(1)).astype(np.float64) * 2 - 1)
    ub_bit = unp(k_opt) @ q

    bbits = bits.reshape(nblk, C, d)
    cen = (2 * bbits.sum(1) > C).astype(np.uint8)
    pm = 2.0 * cen - 1.0
    RH = np.abs(bbits.astype(np.int16) - cen[:, None, :]).sum(2).max(1)
    qs = np.sort(np.abs(q))[::-1]
    csum = np.concatenate([[0.0], np.cumsum(qs)])
    ub_ham = pm @ q + 2 * csum[RH]

    UB = np.minimum(ub_bit, ub_ham)
    s_all = (2.0 * bits - 1.0) @ q
    smax = s_all.max()

    order = np.argsort(-UB)
    best, opened = -np.inf, 0
    for b in order:
        if UB[b] <= best:
            break
        opened += 1
        best = max(best, s_all[b * C:(b + 1) * C].max())
    argmax_ok = np.argmax(s_all) == np.argmax(
        np.where(np.isin(np.arange(N) // C, order[:opened]), s_all, -np.inf))

    beta = 10.0
    cutoff = smax - (np.log(N) + 27.6) / beta        # pruned mass <= 1e-12
    keep = UB >= cutoff
    lz_all = beta * smax + np.log(np.exp(beta * (s_all - smax)).sum())
    lz_kept = beta * smax + np.log(np.exp(beta * (s_all[keep.repeat(C)] - smax)).sum())
    bound = np.exp(beta * (UB[~keep] - smax)).sum() if (~keep).any() else 0.0
    print(f"{label}: N={N}  argmax exact={argmax_ok}  argmax blocks opened {opened}/{nblk} "
          f"({100*opened/nblk:.2f}%)  Gibbs(beta=10) opened {100*keep.mean():.2f}%  "
          f"logZ err={lz_all-lz_kept:.1e} (pruned-mass bound {bound:.1e})")


evaluate(make_clustered(), "clustered (4096 anchors, <=5 flips)")
evaluate((rng.random((N, d)) < 0.5).astype(np.uint8), "uniform random    ")
