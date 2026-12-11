"""J-28 / XENO-ACOUSTIC-SURGERY -- certified Dinkelbach pruning vs an exhaustive oracle.

A library of N unit-norm 64-D wavefronts, a target projection Q_A, an organ projection
(Q_B,re, Q_B,im) and c0>0. Collateral intensity at B: I_B(t) = |<q_re,K_t>|^2 + |<q_im,K_t>|^2 + c0.
Maximize the target amplitude per unit collateral (Dinkelbach). Chunks are bounded by a
ball: L_B(q) = max(0, |<q,mu>| - R)^2 lower-bounds |<q,K_t>|^2 inside the ball, so
chunk UB = max_t <Q_A,K_t> - lambda*(L_B(q_re)^2 + L_B(q_im)^2 + c0). Best-first, prune if
UB <= incumbent. 20 random draws; oracle = exhaustive FP64. Every number measured.
Scope: N=8192, 512 chunks of 16 (paper: 1M vectors, 65 536 chunks).
"""
import numpy as np

rng = np.random.default_rng(0)
d, N, C = 64, 8192, 16
nch = N // C
c0 = 0.01


def unit_orth(v, rng):
    x = rng.standard_normal(len(v))
    x -= (x @ v) * v
    return x / np.linalg.norm(x)


def draw():
    centers = rng.standard_normal((8, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    K = centers[rng.integers(0, 8, N)] + 0.02 * rng.standard_normal((N, d))
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    QA = rng.standard_normal(d); QA /= np.linalg.norm(QA)
    qre = 0.6 * QA + np.sqrt(1 - 0.36) * unit_orth(QA, rng)
    qim = 0.6 * QA + np.sqrt(1 - 0.36) * unit_orth(QA, rng)
    return K, QA, qre, qim


def oracle(K, QA, qre, qim):
    lam = 0.0
    for _ in range(50):
        num = K @ QA
        den = (K @ qre) ** 2 + (K @ qim) ** 2 + c0
        t = int(np.argmax(num - lam * den))
        new = num[t] / den[t]
        if abs(new - lam) < 1e-12:
            break
        lam = new
    return t, lam


def certified(K, QA, qre, qim):
    mu = K.reshape(nch, C, d).mean(1)
    R = np.linalg.norm(K.reshape(nch, C, d) - mu[:, None], axis=2).max(1)
    num = K @ QA
    den = (K @ qre) ** 2 + (K @ qim) ** 2 + c0
    nummax = num.reshape(nch, C).max(1)
    lam, opened, t_final, iters = 0.0, 0, 0, 0
    for _ in range(50):
        LB = np.maximum(0, np.abs(mu @ qre) - R) ** 2 + np.maximum(0, np.abs(mu @ qim) - R) ** 2 + c0
        UB = nummax - lam * LB
        best, bt = -np.inf, 0
        for blk in np.argsort(-UB):
            if UB[blk] <= best:
                break
            opened += 1
            vals = num[blk * C:(blk + 1) * C] - lam * den[blk * C:(blk + 1) * C]
            i = int(np.argmax(vals))
            if vals[i] > best:
                best, bt = vals[i], blk * C + i
        t_final = bt
        iters += 1
        new = num[bt] / den[bt]
        if abs(new - lam) < 1e-12:
            break
        lam = new
    return t_final, lam, opened, iters


opened, mism, supp, ret, iters = [], 0, [], [], []
for _ in range(20):
    K, QA, qre, qim = draw()
    to, lo = oracle(K, QA, qre, qim)
    tc, lc, op, it = certified(K, QA, qre, qim)
    if tc != to:
        mism += 1
    opened.append(op)
    iters.append(it)
    num = K @ QA
    IB = lambda t: (K[t] @ qre) ** 2 + (K[t] @ qim) ** 2 + c0
    tf = int(np.argmax(num))
    supp.append(IB(tf) / IB(tc))
    ret.append(num[tc] / num[tf])

print(f"20 draws, N={N}, {nch} chunks of {C}, c0={c0}")
print(f"argmax mismatches vs oracle: {mism}/20   (0 = zero false negatives)")
print(f"Dinkelbach iterations: mean {np.mean(iters):.1f}")
print(f"chunks opened per iteration: mean {np.mean(opened)/np.mean(iters):.1f} / {nch}  "
      f"({100*np.mean(opened)/np.mean(iters)/nch:.1f}%)")
print(f"organ-intensity suppression vs best-target baseline: median {np.median(supp):.1f}x  min {min(supp):.1f}x")
print(f"  (c0={c0} floors I_B, so suppression is capped near I_B(focus)/c0 -- the paper's 1e6x must exclude c0)")
print(f"target-amplitude retention vs best-target: mean {np.mean(ret):.3f}")
