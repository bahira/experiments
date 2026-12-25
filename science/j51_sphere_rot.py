"""J-51 / XENO-SPHERE-ROT -- rotational consistency of Plato's Key on spherical embeddings.

360-JEPA (DeepCybo et al., 2026) argues that a 360-degree image encoder must respect the
sphere's geometry: rotating a panorama should rotate its latent representation by the
same rotation. This experiment measures that property on Plato's Key, which aligns two
different embedding families: if the key is a genuine geometric alignment, the aligned
space should inherit each family's response to a rotation.

Setup (measured, reduced scale):
  - the embedding family is a synthetic spherical one: each "image" is an ERP panorama
    sampled from a band-limited random field on S^2 (random spherical-harmonics
    coefficient field, degrees <= KMAX), resampled at 64x32 equirectangular pixels;
  - two families = two independent random projections of the 2048-d pixel vector to
    HIDDEN dimensions (like two different encoders), and the key is fitted on them with
    the same closed-form Procrustes as plato/m06_plato_real_d.py;
  - a rotation is an exact yaw (rotation about the polar axis), which on an ERP is an
    exact cyclic shift of columns; the corresponding action in embedding space is
    estimated by linear regression of the shifted embeddings on the originals, and
    compared with the true generator of the shift.

Reported: alignment cosine on held-out panoramas (key quality), cosine between the
estimated rotation operator and the true generator (rotation consistency), for the raw
embeddings and after the key; and the drift as a function of the yaw angle.
"""
import os
import numpy as np

rng = np.random.default_rng(0)
W, H = 64, 32                 # ERP resolution (pixels)
KMAX = 6                     # band-limit of the field on S^2
NPAN = 512                   # panoramas
HIDDEN = int(os.environ.get("J51_D", "128"))  # embedding width of each family
NTRAIN = 384
SHIFTS = [1, 4, 8, 16]        # column shifts (1 column = 360/64 = 5.625 degrees)


def sph_harm(l, m, theta, phi):
    """Real spherical harmonic Y_lm (normalized) via SciPy or exact NumPy Legendre fallback."""
    try:
        from scipy.special import sph_harm_y
        if m < 0:
            y = sph_harm_y(l, -m, theta, phi)
            return np.sqrt(2.0) * np.imag(y)
        if m > 0:
            y = sph_harm_y(l, m, theta, phi)
            return np.sqrt(2.0) * np.real(y)
        return np.real(sph_harm_y(l, 0, theta, phi))
    except ImportError:
        import math
        k = abs(m)
        x = np.cos(theta)
        s = np.sqrt(np.maximum(0.0, 1.0 - x * x))
        pmm = np.ones_like(x, dtype=np.float64)
        if k > 0:
            fact = 1.0
            for j in range(1, k + 1):
                pmm = pmm * (-fact) * s
                fact += 2.0
        if l == k:
            p = pmm
        else:
            pm1 = x * (2 * k + 1) * pmm
            if l == k + 1:
                p = pm1
            else:
                p_prev2, p_prev1 = pmm, pm1
                for n in range(k + 2, l + 1):
                    p = ((2 * n - 1) * x * p_prev1 - (n + k - 1) * p_prev2) / (n - k)
                    p_prev2, p_prev1 = p_prev1, p
        norm = math.sqrt(((2 * l + 1) / (4.0 * math.pi)) * (math.factorial(l - k) / math.factorial(l + k)))
        if m == 0:
            return norm * p
        if m > 0:
            return math.sqrt(2.0) * norm * p * np.cos(k * phi)
        return math.sqrt(2.0) * norm * p * np.sin(k * phi)


def panorama():
    """Band-limited random field on S^2 sampled on an ERP grid, normalized."""
    th = np.linspace(0, np.pi, H)[:, None]                 # polar
    ph = np.linspace(0, 2 * np.pi, W, endpoint=False)[None, :]
    th, ph = np.broadcast_arrays(th, ph)
    f = np.zeros((H, W))
    for l in range(0, KMAX + 1):
        for m in range(-l, l + 1):
            c = rng.standard_normal() * (l + 1.0) ** -1.0
            f += c * sph_harm(l, m, th, ph)
    f -= f.mean()
    return f / (np.linalg.norm(f) + 1e-12)


def shift(img, k):
    """Exact yaw rotation on an ERP: cyclic column shift."""
    return np.roll(img, k, axis=1)


def procrustes(X, Y):
    U, S, Vt = np.linalg.svd(X.T @ Y)
    R = Vt.T @ U.T
    s = S.sum() / (X ** 2).sum()
    return R, s


def generator(proj, k):
    """Best linear operator G (HIDDEN x HIDDEN) with proj(shift(img,k)) ~ G proj(img)."""
    X = PIX @ proj
    Y = np.array([shift(p, k) for p in PANS]).reshape(NPAN, -1) @ proj
    G, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return G


def cos(A, B):
    return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


PANS = np.array([panorama() for _ in range(NPAN)])
PIX = PANS.reshape(NPAN, -1)
projA = rng.standard_normal((PIX.shape[1], HIDDEN)) / np.sqrt(PIX.shape[1])
projB = rng.standard_normal((PIX.shape[1], HIDDEN)) / np.sqrt(PIX.shape[1])
EA, EB = PIX @ projA, PIX @ projB
mxA, mxB = EA[:NTRAIN].mean(0), EB[:NTRAIN].mean(0)
Xc = EA[:NTRAIN] - mxA
R, s = procrustes(Xc, EB[:NTRAIN] - mxB)
Xm = s * (EA[NTRAIN:] - mxA) @ R.T + mxB
cos_holdout = cos(Xm, EB[NTRAIN:])

print(f"ERP {W}x{H}, band-limited field (l<={KMAX}), {NPAN} panoramas, hidden {HIDDEN}")
print(f"key: Procrustes A->B on {NTRAIN} train, held-out cosine = {cos_holdout:.4f}")
print(f"{'yaw deg':>8} {'shift':>6} {'raw cos(G,Gtrue)':>17} {'aligned cos':>12} {'aligned drift':>14}")
for k in SHIFTS:
    GA = generator(projA, k)
    GB = generator(projB, k)
    # aligned operator: the key maps A -> B as x_B ~ s R x_A, so GA transports to R GA R^T
    Gm = R @ GA @ R.T
    drift = np.linalg.norm(Gm - GB) / np.linalg.norm(GB)
    print(f"{360*k/W:8.2f} {k:6d} {cos(GA, GB):17.4f} {cos(Gm, GB):12.4f} {drift:14.4f}")
print("\n(if the key is geometric, the aligned operator should match the B-generator far")
print(" better than the raw A-generator does: aligned cos -> 1, drift -> 0)")
