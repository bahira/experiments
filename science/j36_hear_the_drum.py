"""J-36 reduced-scale experiment: O(2) gauge averaging vs canonical gauge.

Spec: docs/goal/J-36-spec.md, section 3.  numpy + stdlib only, CPU.

Family  r(theta) = 1 + a2 cos2t + b2 sin2t + a3 cos3t + b3 sin3t.
Solver  5-point Dirichlet Laplacian, 65x65 grid on [-1.4,1.4]^2, mask r<R, eigvalsh.
Library 8 shapes x 16 rotations = 128 entries (paper: N = 2^20).
Query   entry 0 (shape 0, rotation 0), noisy spectrum.
Gauge   canonical: b2 = 0, a2 >= 0; (a2,b2) rotate by 2phi, (a3,b3) by 3phi.
Metric  relative audio error E = ||x_true - x_recon|| / ||x_true||.
"""

import numpy as np

# ---------------------------------------------------------------- parameters
N_GRID = 65
HALF = 1.4
QUERY = (0.057, -0.031, 0.041, 0.026)   # a2, b2, a3, b3
N_SHAPES = 8
N_ROT = 16
COEF_RANGE = 0.06
K_COMPUTE = 16          # solve first 16, then truncate the top 6
K_KEEP = 10
NOISE_FRAC = 0.05
SIGMA_FRAC = 0.08
FS = 8000
DUR = 0.5
SEED = 20261211

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------------------------------------------------------------- geometry
def radial(theta, c):
    a2, b2, a3, b3 = c
    return (1.0
            + a2 * np.cos(2 * theta) + b2 * np.sin(2 * theta)
            + a3 * np.cos(3 * theta) + b3 * np.sin(3 * theta))


def rotate_coeffs(c, phi):
    """Coefficients of r(theta - phi) (shape rotated by +phi)."""
    a2, b2, a3, b3 = c
    return (a2 * np.cos(2 * phi) - b2 * np.sin(2 * phi),
            a2 * np.sin(2 * phi) + b2 * np.cos(2 * phi),
            a3 * np.cos(3 * phi) - b3 * np.sin(3 * phi),
            a3 * np.sin(3 * phi) + b3 * np.cos(3 * phi))


def canonical(c):
    """Rotate so that b2 = 0 and a2 >= 0 (the canonical gauge)."""
    a2, b2 = c[0], c[1]
    phi = -0.5 * np.arctan2(b2, a2)
    return rotate_coeffs(c, phi)


# ---------------------------------------------------------------- solver
def mask_of(c):
    xs = np.linspace(-HALF, HALF, N_GRID)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    theta = np.arctan2(Y, X)
    r = np.hypot(X, Y)
    return r < radial(theta, c)


def laplacian(mask):
    n = N_GRID
    pts = np.argwhere(mask)
    m = len(pts)
    idx = -np.ones((n, n), dtype=np.int64)
    idx[mask] = np.arange(m)
    h = 2.0 * HALF / (n - 1)
    inv = 1.0 / h ** 2
    A = np.zeros((m, m))
    p = np.arange(m)
    A[p, p] = 4.0 * inv
    for di, dj in DIRS:
        ii = pts[:, 0] + di
        jj = pts[:, 1] + dj
        ok = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
        ok2 = np.zeros_like(ok)
        ok2[ok] = mask[ii[ok], jj[ok]]
        q = idx[ii[ok2], jj[ok2]]
        A[p[ok2], q] += -inv
    return A


def spectrum(c, k=K_KEEP):
    w = np.linalg.eigvalsh(laplacian(mask_of(c)))
    return w[:K_COMPUTE][:k]          # first 16, top 6 truncated, keep 10


# ---------------------------------------------------------------- audio
def synth(lam):
    t = np.arange(int(FS * DUR)) / FS
    f = 80.0 * np.sqrt(lam[:K_KEEP] / lam[0])
    x = np.zeros_like(t)
    for fk in f:
        x += np.exp(-3.0 * t) * np.sin(2 * np.pi * fk * t)
    return x


def audio_error(x_true, x_rec):
    return float(np.linalg.norm(x_true - x_rec) / np.linalg.norm(x_true))


def posterior(lam_q, spectra):
    sigma = SIGMA_FRAC * np.mean(lam_q)
    d2 = np.sum((spectra - lam_q) ** 2, axis=1)
    logw = -d2 / (2 * sigma ** 2)
    w = np.exp(logw - logw.max())
    return w / w.sum(), d2, sigma


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    shapes = [QUERY] + [tuple(rng.uniform(-COEF_RANGE, COEF_RANGE, 4))
                        for _ in range(N_SHAPES - 1)]
    phis = 2 * np.pi * np.arange(N_ROT) / N_ROT

    coeffs, spectra = [], []
    for s in shapes:                     # entry = shape * N_ROT + rotation
        for phi in phis:
            c = rotate_coeffs(s, phi)
            coeffs.append(c)
            spectra.append(spectrum(c))
    coeffs = np.array(coeffs)
    spectra = np.array(spectra)

    # ---- solver sanity: rotation invariance of the spectrum
    rel_rot = np.abs(spectra[:N_ROT] - spectra[0]) / spectra[0]
    max_rot = float(rel_rot.max())

    # ---- query: entry 0, noisy spectrum
    lam_true = spectra[0]
    noise_rng = np.random.default_rng(SEED + 1)
    lam_q = lam_true * (1.0 + NOISE_FRAC * noise_rng.standard_normal(K_KEEP))

    # ---- posterior (same weights with and without gauge)
    w, d2, sigma = posterior(lam_q, spectra)

    c_unc = w @ coeffs                                   # unconstrained mean
    c_can = np.array([canonical(tuple(c)) for c in coeffs])
    c_g = w @ c_can                                      # gauge-fixed mean

    # ---- reconstruction
    x_true = synth(lam_true)
    E_unc = audio_error(x_true, synth(spectrum(tuple(c_unc))))
    E_g = audio_error(x_true, synth(spectrum(tuple(c_g))))
    E_oracle = audio_error(x_true, synth(spectra[0]))     # delta at entry 0
    E_noise = audio_error(x_true, synth(lam_q))           # extra: noise-only floor

    # ---- perfect-gauge diagnostic: reconstruct the query's own canonical shape
    lam_best = spectrum(canonical(QUERY))
    E_best = audio_error(x_true, synth(lam_best))

    # ---- solver sanity against the analytic disk (first Bessel zero)
    lam_disk = spectrum((0.0, 0.0, 0.0, 0.0))
    disk_rel = float(abs(lam_disk[0] - 5.783185962946785) / 5.783185962946785)

    # ---- self-check of the gauge
    a2c, b2c = c_can[:, 0], c_can[:, 1]
    assert np.max(np.abs(b2c)) < 1e-12, "canonical gauge must give b2 = 0"
    assert np.min(a2c) >= -1e-12, "canonical gauge must give a2 >= 0"

    mass = float(w[:N_ROT].sum())                         # mass on query rotations
    amp_true = float(np.hypot(QUERY[0], QUERY[1]))
    amp_unc = float(np.hypot(c_unc[0], c_unc[1]))
    amp_g = float(np.hypot(c_g[0], c_g[1]))

    fmt = lambda v: "[" + ", ".join(f"{x:+.5f}" for x in v) + "]"
    print("=== J-36 reduced-scale experiment (numpy, CPU) ===")
    print(f"library            : {N_SHAPES} shapes x {N_ROT} rotations = "
          f"{len(coeffs)} entries   (paper: N = 2^20 = 1,048,576)")
    print(f"grid               : {N_GRID}x{N_GRID} on [{-HALF},{HALF}]^2, "
          f"5-point Dirichlet, eigvalsh")
    print(f"query              : a2={QUERY[0]:+.4f} b2={QUERY[1]:+.4f} "
          f"a3={QUERY[2]:+.4f} b3={QUERY[3]:+.4f}  (= entry 0)")
    print(f"query lambda true  : {fmt(lam_true)}")
    print(f"query lambda noisy : {fmt(lam_q)}")
    print(f"sigma              : {sigma:.5f}  (= {SIGMA_FRAC} * mean(lambda_q))")
    print(f"posterior mass on the {N_ROT} query rotations: {mass:.6f}")
    print(f"rotation check     : max_phi |l(phi)-l(0)|/l(0) = {100 * max_rot:.4f} %"
          f"   (< 2 %: {'PASS' if max_rot < 0.02 else 'FAIL'})")
    print(f"disk check         : lambda1 = {lam_disk[0]:.5f} vs Bessel "
          f"5.78319  (rel err {100 * disk_rel:.3f} %)")
    print(f"oracle E (delta at entry 0)                : {E_oracle:.6e}")
    print(f"extra: noise-only floor (synth from lambda_q): {E_noise:.6f}")
    print(f"extra: perfect-gauge E (canonical query)   : {E_best:.6f}")
    top = np.argsort(w)[::-1][:6]
    print("top posterior entries (idx, weight, d^2): "
          + ", ".join(f"({int(i)}, {w[i]:.4f}, {d2[i]:.2f})" for i in top))
    print(f"d^2 of the 16 query rotations: min {d2[:N_ROT].min():.2f} "
          f"median {np.median(d2[:N_ROT]):.2f} max {d2[:N_ROT].max():.2f}")
    print(f"E unconstrained (O(2)-averaged)            : {E_unc:.6f}")
    print(f"E gauge-fixed (b2=0, a2>=0)                : {E_g:.6f}")
    print(f"ratio E_unconstrained / E_gauge-fixed      : {E_unc / E_g:.4f}")
    print(f"posterior-mean coefficients unconstrained: {fmt(c_unc)}")
    print(f"posterior-mean coefficients gauge-fixed  : {fmt(c_g)}")
    print(f"true coefficients              : {fmt(np.array(QUERY))}")
    print(f"(a2,b2) amplitude: true {amp_true:.5f} | unconstrained {amp_unc:.5f}"
          f" | gauge-fixed {amp_g:.5f}")
    ok = (E_unc > 2 * E_g) and (E_g < 0.25)
    print(f"PASS criterion (E_unc > 2*E_g and E_g < 0.25): "
          f"{'PASS' if ok else 'FAIL'} "
          f"({E_unc:.4f} > {2 * E_g:.4f}: {E_unc > 2 * E_g}; "
          f"{E_g:.4f} < 0.25: {E_g < 0.25})")

    # ---- extra (not in the spec): the noise seed is unspecified, so sweep it
    N_SEEDS = 20
    rows = []
    for s in range(N_SEEDS):
        nr = np.random.default_rng(SEED + 1 + s)
        lq = lam_true * (1.0 + NOISE_FRAC * nr.standard_normal(K_KEEP))
        ws, _, _ = posterior(lq, spectra)
        eu = audio_error(x_true, synth(spectrum(tuple(ws @ coeffs))))
        eg = audio_error(x_true, synth(spectrum(tuple(ws @ c_can))))
        rows.append((eu, eg, float(ws[:N_ROT].sum())))
    rows = np.array(rows)
    ratio = rows[:, 0] / rows[:, 1]
    print(f"--- extra: {N_SEEDS} noise seeds (the spec fixes none) ---")
    for name, col in (("E_unc", rows[:, 0]), ("E_gauge", rows[:, 1]),
                      ("ratio", ratio), ("mass_orbit", rows[:, 2])):
        print(f"{name:11s}: median {np.median(col):.4f}  "
              f"min {col.min():.4f}  max {col.max():.4f}")
    print(f"passes E_unc>2E_g: {int(np.sum(rows[:, 0] > 2 * rows[:, 1]))}/{N_SEEDS};"
          f"  passes E_g<0.25: {int(np.sum(rows[:, 1] < 0.25))}/{N_SEEDS};"
          f"  passes both: "
          f"{int(np.sum((rows[:, 0] > 2 * rows[:, 1]) & (rows[:, 1] < 0.25)))}"
          f"/{N_SEEDS}")


if __name__ == "__main__":
    main()
