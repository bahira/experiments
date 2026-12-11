"""J-16 / XENO-RADIANCE-CAUSTIC -- certified tail pruning vs exhaustive kernel gather.

A caustic ring (radius 0.75) plus a uniform background are stored as surfels (position,
RGB value). A query x scores every surfel with w = exp(-beta/2 ||x - k||^2); the answer
is L = sum(w V)/sum(w) and ln Z = logsumexp(log w). Blocks (Morton-sorted) are bounded by
a ball around their centroid: log w <= -beta/2 max(0, ||q-mu|| - R)^2, and a block is
pruned only when that bound is below the current best log-weight minus 28 (certified).
Every number measured. Scope: N=4096 surfels in 3D (paper: 2^20 surfels, 32-D keys).
"""
import numpy as np

rng = np.random.default_rng(0)
N, NRING = 4096, 1024
sigma = 0.05
beta = 1.0 / sigma ** 2

th = rng.uniform(0, 2 * np.pi, NRING)
ring = np.stack([0.75 * np.cos(th), 0.75 * np.sin(th), 0.05 * rng.standard_normal(NRING)], 1)
bg = rng.uniform(-1.5, 1.5, (N - NRING, 3))
X = np.vstack([ring, bg])
V = 1.0 + 0.5 * X


def morton3d(p, bits=10):
    q = ((p + 2.0) / 4.0 * ((1 << bits) - 1)).astype(np.int64)     # [-2,2] -> [0, 2^bits)
    code = np.zeros(len(q), np.int64)
    for b in range(bits):
        for a in range(3):
            code |= ((q[:, a] >> b) & 1) << (3 * b + a)
    return code


order = np.argsort(morton3d(X))
X = X[order]
V = V[order]
NBLK = 64
B = N // NBLK
blocks = X.reshape(NBLK, B, 3)
mu = blocks.mean(1)
R = np.linalg.norm(blocks - mu[:, None], axis=2).max(1)


def gather(q, prune=True):
    d2 = ((X - q) ** 2).sum(1)
    lw = -0.5 * beta * d2
    if not prune:
        w = np.exp(lw - lw.max())
        return (w @ V) / w.sum(), lw.max() + np.log(w.sum()), 1.0, -np.inf
    bd = np.linalg.norm(q[None, :] - mu, axis=1)
    bound = -0.5 * beta * np.maximum(0.0, bd - R) ** 2
    o = np.argsort(-bound)
    best = -np.inf
    keep = np.zeros(NBLK, bool)
    for blk in o:
        if bound[blk] < best - 28.0:
            break
        keep[blk] = True
        best = max(best, lw[blk * B:(blk + 1) * B].max())
    lwk = lw[keep.repeat(B)]
    vk = V[keep.repeat(B)]
    w = np.exp(lwk - lwk.max())
    L = (w @ vk) / w.sum()
    lnZ = lwk.max() + np.log(w.sum())
    worst_pruned = lw[~keep.repeat(B)].max() if (~keep).any() else -np.inf
    cert = worst_pruned - best            # must be < -28: nothing pruned could matter
    return L, lnZ, keep.mean(), cert


print(f"N={N} surfels ({NRING} ring + {N-NRING} background), beta={beta:.1f} (sigma={sigma}), {NBLK} blocks of {B}")
print(f"{'query':>9s} {'RGB max err':>12s} {'lnZ err':>9s} {'opened':>7s} {'cert gap':>9s} {'lnZ':>10s}")
qs = {"ring": ring[0], "bg": bg[0], "interior": np.array([0.45, 0.45, 0.45])}
res = {}
for name, q in qs.items():
    Lp, lzp, frac, cert = gather(q, True)
    Lr, lzr, _, _ = gather(q, False)
    res[name] = (Lp, lzp, frac)
    print(f"{name:>9s} {np.abs(Lp - Lr).max():12.2e} {abs(lzp - lzr):9.2e} {100*frac:6.1f}% {cert:9.2f} {lzp:10.3f}")

Lp2, lzp2, frac2, _ = gather(qs["ring"], True)
Lp1, lzp1, frac1, _ = gather(qs["ring"], True)
print(f"\ndeterminism: two runs bit-identical = {np.array_equal(Lp1, Lp2) and lzp1 == lzp2}")
print(f"ring lnZ {res['ring'][1]:.3f} vs background lnZ {res['bg'][1]:.3f} -> "
      f"ring denser: {res['ring'][1] > res['bg'][1]}")
print("PASS criterion (RGB err < 1e-9 and <25% opened on ring):",
      np.abs(gather(qs['ring'], True)[0] - gather(qs['ring'], False)[0]).max() < 1e-9
      and res['ring'][2] < 0.25)
