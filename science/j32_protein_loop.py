"""J-32 reduced-scale CPU experiment -- anchor-conditioned loop inpainting.

Synthetic (explicitly synthetic, single-basin) stand-in for the paper's
undescribed loop manifold:
  base = 32 Cα points on a circular arc, adjacent distance 3.8 Å
  conf = base + sum_{k=1..4} a_k sin(pi k j/31) v_k ,  a_k = 2^-k Å, v_k ~ N(0,I3)
  then every bond length renormalised to 3.8 Å.

Reduced scale: N = 2^14 = 16,384 (paper: 2^20). 16 anchor residues
(0..7, 24..31), 16 masked residues (8..23) = 48 masked coordinates.
Kernel = Euclidean Boltzmann restricted to the 48 anchor coordinates.
AABB-L2 pruning with chunks of 128, opened if bound < 3h.

numpy + stdlib only. No downloads, no GPU.
"""
import time
import numpy as np

# ----------------------------- configuration -----------------------------
SEED = 0
RES = 32
BOND = 3.8
N = 1 << 14                      # 16,384
N_QUERY = 384
N_LIB = N - N_QUERY             # 16,000
CHUNK = 128
ANCHOR_RES = np.r_[0:8, 24:32]   # 16 flanking residues
MASK_RES = np.arange(8, 24)      # 16 central residues
ANCHOR_IDX = (ANCHOR_RES[:, None] * 3 + np.arange(3)).ravel()   # 48 coords
MASK_IDX = (MASK_RES[:, None] * 3 + np.arange(3)).ravel()       # 48 coords
OPEN_FACTOR = 3.0               # open chunk if AABB lower bound < 3h

rng = np.random.default_rng(SEED)

# ----------------------------- base arc ----------------------------------
# The spec fixes only the adjacent Cα distance; the arc curvature is not
# specified. We choose a semicircle (angular span pi) as an explicit stand-in.
SPAN = np.pi
DTHETA = SPAN / (RES - 1)
R_ARC = BOND / (2.0 * np.sin(DTHETA / 2.0))
theta = np.arange(RES) * DTHETA
base = np.stack([R_ARC * np.cos(theta), R_ARC * np.sin(theta),
                 np.zeros(RES)], axis=1)                       # (32, 3)


def generate(n):
    """n synthetic conformations, bond lengths renormalised to BOND."""
    j = np.arange(RES)
    S = np.sin(np.pi * np.outer(np.arange(1, 5), j) / (RES - 1))   # (4, 32)
    amp = 2.0 ** -np.arange(1, 5)                                  # (4,)
    V = rng.standard_normal((n, 4, 3))                             # (n, 4, 3)
    disp = np.einsum('k,kj,nka->nja', amp, S, V)                   # (n, 32, 3)
    P = base[None] + disp
    b = np.diff(P, axis=1)                                         # (n, 31, 3)
    b = b / np.linalg.norm(b, axis=2, keepdims=True) * BOND
    out = np.empty_like(P)
    out[:, 0] = P[:, 0]
    out[:, 1:] = P[:, :1] + np.cumsum(b, axis=1)
    return out


def kabsch(P, Q):
    """Rotation R and translation t minimising |R P + t - Q| (no scaling)."""
    pc = P - P.mean(0)
    qc = Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, Q.mean(0) - R @ P.mean(0)


def superpose_rmsd(E, q, use_anchor=ANCHOR_RES):
    """Superpose E on q using the anchor residues, return (loop_rmsd, anchor_rmsd)."""
    R, t = kabsch(E[use_anchor], q[use_anchor])
    Et = E @ R.T + t
    loop = np.sqrt(np.mean((Et[MASK_RES] - q[MASK_RES]) ** 2))
    anch = np.sqrt(np.mean((Et[use_anchor] - q[use_anchor]) ** 2))
    return loop, anch


# ----------------------------- data --------------------------------------
conf = generate(N)
ref = base[ANCHOR_RES]
for i in range(N):                       # Kabsch-align each on the 16 anchors
    R, t = kabsch(conf[i, ANCHOR_RES], ref)
    conf[i] = conf[i] @ R.T + t
X = conf.reshape(N, RES * 3)             # (N, 96)

perm = rng.permutation(N)
lib, qry = X[perm[:N_LIB]], X[perm[N_LIB:]]
lib_res = lib.reshape(N_LIB, RES, 3)
qry_res = qry.reshape(N_QUERY, RES, 3)
lib_a, lib_l = lib[:, ANCHOR_IDX], lib[:, MASK_IDX]
qry_a, qry_l = qry[:, ANCHOR_IDX], qry[:, MASK_IDX]

# ----------------------------- bandwidth h -------------------------------
sub = rng.choice(N_LIB, 256, replace=False)
A = lib_a[sub]
d2sub = ((A[:, None] - A[None]) ** 2).sum(-1)
np.fill_diagonal(d2sub, np.inf)
h = float(np.median(np.sqrt(d2sub.min(1))))

# ----------------------------- AABB chunk bounds -------------------------
nchunk = N_LIB // CHUNK
chunk_a = lib_a[:nchunk * CHUNK].reshape(nchunk, CHUNK, 48)
amin, amax = chunk_a.min(1), chunk_a.max(1)          # (nchunk, 48)

# ----------------------------- main loop ---------------------------------
loop_rmsd = {k: np.empty(N_QUERY) for k in ('oracle', 'R0', 'R1', 'kernel', 'kernel_pruned')}
anch_rmsd = {k: np.empty(N_QUERY) for k in ('oracle', 'R0', 'R1', 'kernel', 'kernel_pruned')}
neff = np.empty(N_QUERY)
opened_frac = np.empty(N_QUERY)
times = np.empty(N_QUERY)
aabb_violation = 0.0
E0 = lib_res.mean(0)                                  # unconditional mean loop

for qi in range(N_QUERY):
    q = qry_res[qi]
    qa = qry_a[qi]
    t0 = time.perf_counter()
    da2 = ((lib_a - qa) ** 2).sum(1)                  # (16000,)
    logw = -da2 / (2.0 * h * h)
    logw -= logw.max()
    w = np.exp(logw)
    sw = w.sum()
    neff[qi] = sw * sw / (w @ w)
    wn = w / sw
    est = (wn @ lib).reshape(RES, 3)                 # kernel posterior mean
    times[qi] = (time.perf_counter() - t0) * 1e3

    # AABB lower bound on anchor distance, per chunk
    lb = np.sqrt((np.maximum(np.maximum(amin - qa, qa - amax), 0.0) ** 2).sum(1))
    opened = lb < OPEN_FACTOR * h
    opened_frac[qi] = opened.mean()
    actual = np.sqrt(da2).reshape(nchunk, CHUNK).min(1)
    aabb_violation = max(aabb_violation, float((lb - actual).max()))

    # pruned estimate (opened chunks only)
    keep = np.repeat(opened, CHUNK)
    wp = w * keep
    est_p = ((wp / wp.sum()) @ lib).reshape(RES, 3)

    nn = int(np.argmin(da2))
    for name, E in (('oracle', q), ('R0', E0), ('R1', lib_res[nn]),
                    ('kernel', est), ('kernel_pruned', est_p)):
        loop_rmsd[name][qi], anch_rmsd[name][qi] = superpose_rmsd(E, q)


def ms(a):
    return f"{a.mean():.4f} ± {a.std():.4f}"


# ----------------------------- report ------------------------------------
bond_dev = np.abs(np.linalg.norm(np.diff(lib_res, axis=1), axis=2) - BOND).max()
print("=" * 72)
print("J-32 reduced-scale CPU experiment -- SYNTHETIC manifold")
print(f"  N = {N} = 2^14   (paper: 2^20)   library {N_LIB} / queries {N_QUERY}   seed {SEED}")
print(f"  base arc: semicircle span {SPAN:.3f} rad, R = {R_ARC:.4f} A, adjacent = {BOND} A")
print(f"  max |bond - 3.8| after generation: {bond_dev:.3e} A")
print(f"  anchors 16 res (0..7,24..31) = 48 coords; masked 16 res (8..23) = 48 coords")
print(f"  h = median NN anchor distance (256 samples) = {h:.5f} A")
print(f"  mean Neff = {neff.mean():.4f} ± {neff.std():.4f}   (min {neff.min():.4f}, max {neff.max():.4f})")
print(f"  AABB chunks of {CHUNK}: opened {100*opened_frac.mean():.3f}% (sd {100*opened_frac.std():.3f}%)"
      f"   max |lb - actual| = {aabb_violation:.3e} (must be <= 0)")
print(f"  per-query kernel wall time: {ms(times)} ms  (NOT comparable to 1.63 ms)")
print("-" * 72)
print(f"  {'method':<14}{'Loop-Middle-RMSD (A)':<26}{'Anchor-RMSD (A)'}")
for k in ('oracle', 'R0', 'R1', 'kernel', 'kernel_pruned'):
    print(f"  {k:<14}{ms(loop_rmsd[k]):<26}{ms(anch_rmsd[k])}")
print("-" * 72)
kl, r0, r1 = loop_rmsd['kernel'].mean(), loop_rmsd['R0'].mean(), loop_rmsd['R1'].mean()
print(f"  kernel beats R0: {kl < r0}   kernel beats R1: {kl < r1}")
print(f"  claim supported (kernel beats both clearly): {kl < r0 and kl < r1}")
print("=" * 72)
