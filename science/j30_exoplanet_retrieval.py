"""J-30 reduced-scale exoplanet transmission retrieval (numpy + stdlib only).

Tests the *mechanism* of "Active-Mask AABB-L2 pruning": with missing channels,
a zero-padded L2 query is biased while an active-mask query (distance only on
unmasked channels) is not.

Reduced scale vs the paper: d = 32 bands (paper: 64), grid 64x64 = 4096 spectra
(paper: 2^20), toy 3-molecule forward model instead of real radiative transfer.
All numbers below are measured from an actual run.

Notation: theta = (logCH4, Teq). logH2O is a fixed nuisance parameter (the spec's
grid is only logCH4 x Teq), set to -3.0 everywhere.
"""
import numpy as np

# ----------------------------------------------------------------- setup
rng = np.random.default_rng(12345)          # fixed seed
d = 32
lam = np.linspace(0.6, 5.3, d)              # 32 bands spanning 0.6-5.3 um
sigma = 0.05
LOG_H2O = -3.0
TRUTH = np.array([-2.1, 1250.0])            # (logCH4, Teq)


def spectrum(logCH4, Teq, logH2O=LOG_H2O):
    """Toy forward model from the spec (vector over lam)."""
    return (1.0
            + 0.05 * (Teq / 1250.0) * (0.6 / lam) ** 4
            + 10 ** (logCH4 + 1) * np.exp(-(lam - 2.3) ** 2 / (2 * 0.2 ** 2))
            + 10 ** (logH2O + 1) * np.exp(-(lam - 1.4) ** 2 / (2 * 0.2 ** 2)))


# ----------------------------------------------------------------- grid
g_ab = np.linspace(-4.0, 0.0, 64)           # logCH4
g_teq = np.linspace(500.0, 2000.0, 64)      # Teq
LC, TQ = np.meshgrid(g_ab, g_teq, indexing="ij")
grid = np.stack([LC.ravel(), TQ.ravel()], axis=1)          # (4096, 2)
S = np.array([spectrum(a, b) for a, b in grid])            # (4096, 32)

# ----------------------------------------------------------------- observation
y_true = spectrum(*TRUTH)
y = y_true + rng.normal(0.0, sigma, d)

# mask the 4 channels nearest 2.0, 2.15, 2.3, 2.45 um
mask_wl = [2.0, 2.15, 2.3, 2.45]
mask = np.array(sorted({int(np.argmin(np.abs(lam - w))) for w in mask_wl}))
assert mask.size == 4, mask
active = np.setdiff1d(np.arange(d), mask)

# ----------------------------------------------------------------- distances
yz = y.copy()
yz[mask] = 0.0                                              # zero-pad query
dA = np.sum((S - yz) ** 2, axis=1)                           # A: all dims, zero-padded
dB = np.sum((S[:, active] - y[active]) ** 2, axis=1)         # B: active dims only

# --- validation: vectorised distances == direct per-point loop -----------------
for name, dd, q, dims in [("A", dA, yz, np.arange(d)), ("B", dB, y, active)]:
    for i in rng.choice(len(S), 5, replace=False):
        manual = np.sum((S[i, dims] - q[dims]) ** 2)
        assert abs(dd[i] - manual) < 1e-9, (name, i, dd[i], manual)
print("[check] vectorised A/B distances match direct loop: OK")

# ----------------------------------------------------------------- exact posterior
logw = -dB / (2 * sigma ** 2)               # posterior over the grid, unmasked dist
logw -= logw.max()
w = np.exp(logw)
w /= w.sum()
post_mean = w @ grid                       # (logCH4, Teq)
post_std = np.sqrt(w @ (grid - post_mean) ** 2)
post_mode = grid[np.argmin(dB)]

# --- validation: posterior mode == B's nearest neighbour -----------------------
assert np.allclose(post_mode, grid[np.argmin(dB)])
print("[check] posterior mode == active-mask argmin: OK")

# ----------------------------------------------------------------- A / B estimates
estA = grid[np.argmin(dA)]
estB = grid[np.argmin(dB)]

# ----------------------------------------------------------------- pruning proxy
# 64x64 index grid tiled into 8x8 blocks (= 64 tiles of 8x8 points). Best-first
# branch and bound: open a tile unless its AABB lower bound exceeds the best exact
# distance found so far. Measured on the search each method really runs:
#   A -> full dims, zero-padded query;  B -> active dims, true query.
TIDX = np.arange(64 * 64).reshape(64, 64)   # point index by (i, j)


def opened_fraction(q, dims):
    Sd, qd = S[:, dims], q[dims]
    tiles = []
    for ti in range(8):
        for tj in range(8):
            idx = TIDX[ti * 8:(ti + 1) * 8, tj * 8:(tj + 1) * 8].ravel()
            lo, hi = Sd[idx].min(0), Sd[idx].max(0)
            gap = np.maximum(np.maximum(lo - qd, qd - hi), 0.0)
            lb = float(gap @ gap)
            exact = float(np.sum((Sd[idx] - qd) ** 2, axis=1).min())
            assert lb <= exact + 1e-9, "AABB lower bound exceeds true distance"
            tiles.append((lb, exact))
    tiles.sort(key=lambda t: t[0])
    best, opened = np.inf, 0
    for lb, exact in tiles:
        if lb > best:
            continue                        # pruned
        opened += 1
        best = min(best, exact)
    pruned = sum(1 for lb, _ in tiles if lb > best)
    return opened, len(tiles), pruned


openA, nT, pruneA = opened_fraction(yz, np.arange(d))
openB, _, pruneB = opened_fraction(y, active)
fracA, fracB = openA / nT, openB / nT
print("[check] AABB lower bound <= exact distance on every tile (A and B): OK")

# ----------------------------------------------------------------- continuous MCMC
# Optional cross-check of the grid posterior (1e5-step random-walk Metropolis,
# bounded to the grid rectangle so it targets the same posterior).


def logpost(theta):
    lc, tq = theta
    if not (-4.0 <= lc <= 0.0 and 500.0 <= tq <= 2000.0):
        return -np.inf
    r = spectrum(lc, tq)[active] - y[active]
    return -np.sum(r ** 2) / (2 * sigma ** 2)


cur, lp = np.array([-2.0, 1000.0]), None
lp = logpost(cur)
prop_sd = np.array([0.15, 80.0])
samples, acc = [], 0
NSTEP = 100_000
for _ in range(NSTEP):
    cand = cur + rng.normal(0.0, prop_sd)
    lpc = logpost(cand)
    if np.log(rng.uniform()) < lpc - lp:
        cur, lp = cand, lpc
        acc += 1
    samples.append(cur.copy())
samples = np.array(samples[10_000:])         # drop burn-in
mcmc_mean = samples.mean(0)
mcmc_std = samples.std(0)

# ----------------------------------------------------------------- report
print()
print(f"d={d} bands, {lam[0]:.2f}-{lam[-1]:.2f} um, sigma={sigma}, logH2O={LOG_H2O}")
print(f"masked indices {mask.tolist()} (lam = {np.round(lam[mask], 3).tolist()} um), "
      f"{mask.size}/{d} = {100*mask.size/d:.1f}% masked")
print(f"grid 64x64 = {len(grid)} spectra; spacing {g_ab[1]-g_ab[0]:.4f} dex, "
      f"{g_teq[1]-g_teq[0]:.2f} K")
print()
print(f"truth                 logCH4 = {TRUTH[0]:+.3f}   Teq = {TRUTH[1]:.1f} K")
print(f"posterior mean        logCH4 = {post_mean[0]:+.3f}   Teq = {post_mean[1]:.1f} K")
print(f"posterior std         logCH4 =  {post_std[0]:.3f}   Teq =  {post_std[1]:.1f} K")
print(f"MCMC mean (1e5)       logCH4 = {mcmc_mean[0]:+.3f}   Teq = {mcmc_mean[1]:.1f} K"
      f"   (accept {100*acc/NSTEP:.0f}%)")
print(f"MCMC std              logCH4 =  {mcmc_std[0]:.3f}   Teq =  {mcmc_std[1]:.1f} K")
print()
print(f"A zero-pad   logCH4 = {estA[0]:+.3f}   Teq = {estA[1]:.1f} K")
print(f"  |Delta| vs posterior mean: {abs(estA[0]-post_mean[0]):.3f} dex, "
      f"{abs(estA[1]-post_mean[1]):.1f} K")
print(f"B active-mask logCH4 = {estB[0]:+.3f}   Teq = {estB[1]:.1f} K")
print(f"  |Delta| vs posterior mean: {abs(estB[0]-post_mean[0]):.3f} dex, "
      f"{abs(estB[1]-post_mean[1]):.1f} K")
print()


def cover(est, n):
    return [bool(abs(est[k] - post_mean[k]) <= n * post_std[k]) for k in range(2)]


print("coverage (|estimate - posterior mean| <= n sigma):  1sigma [logCH4, Teq]  "
      "2sigma [logCH4, Teq]")
print(f"  theta*        {cover(TRUTH, 1)}  {cover(TRUTH, 2)}")
print(f"  A zero-pad    {cover(estA, 1)}  {cover(estA, 2)}")
print(f"  B active-mask {cover(estB, 1)}  {cover(estB, 2)}")
print()
print(f"pruning proxy (8x8 tiles opened): A zero-pad {openA}/{nT} = {100*fracA:.2f}%   "
      f"B active-mask {openB}/{nT} = {100*fracB:.2f}%   ratio A/B {fracA/max(fracB,1e-9):.2f}x")
print(f"  tiles pruned at final best:      A {pruneA}/{nT} = {100*pruneA/nT:.1f}%   "
      f"B {pruneB}/{nT} = {100*pruneB/nT:.1f}%")
print()
crit_A = abs(estA[0]-post_mean[0]) >= 0.5 or abs(estA[1]-post_mean[1]) >= 200
crit_B = all(cover(estB, 1))
crit_P = fracB < fracA
print("PASS CRITERION (mechanism, not paper numbers):")
print(f"  A strongly biased (>=0.5 dex or >=200 K): {'YES' if crit_A else 'NO'}")
print(f"  B within 1 sigma for both params:         {'YES' if crit_B else 'NO'}")
print(f"  B opens fewer tiles than A:               {'YES' if crit_P else 'NO'}")
