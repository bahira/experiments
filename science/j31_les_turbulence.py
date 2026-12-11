#!/usr/bin/env python3
"""J-31 (reduced scale): data-driven SGS LES closure by isometric kernel regression.

Implements section 3 of docs/goal/J-31-spec.md with numpy + stdlib only.

  1. pseudo-spectral 2D incompressible Navier-Stokes DNS
     (128^2, 2/3 dealiasing, nu = 1e-4, forcing in k in [1,3])
     with a 64^2 / 256^2 grid-convergence check and inviscid conservation checks
  2. Gaussian filter (Delta = 4 cells), SGS stress tau_ij (3 independent 2D parts)
  3. 4x4 resolved-velocity patch x 2 components = 32-D features
  4. Nadaraya-Watson kernel regression, exp(-28) weight cutoff
  5. Smagorinsky / zero / linear least-squares baselines,
     shuffled-label control, error-vs-N curve, ms/query

REDUCED SCALE: grid 128^2, library N = 16,384 cells, 32-D features.
The paper uses N = 2^20 = 1,048,576 patches in R^32.
Every number printed here comes from an actual run.
"""
import os

# keep BLAS single-threaded so the ms/query figure is a 1-core figure
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import math
import time

import numpy as np

L = 2.0 * math.pi  # periodic box


# ----------------------------------------------------------------------------
# spectral grid helpers
# ----------------------------------------------------------------------------
def wavenumbers(n):
    """Integer wavenumbers for a 2*pi box (rfft2 layout: kx full, ky half)."""
    kx = np.fft.fftfreq(n) * n
    ky = np.fft.rfftfreq(n) * n
    return kx, ky


def k2_grid(kx, ky):
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    k2s = k2.copy()
    k2s[0, 0] = 1.0  # avoid 0/0; the (0,0) mode is handled explicitly
    return k2, k2s


# ----------------------------------------------------------------------------
# 2D incompressible Navier-Stokes (vorticity-streamfunction, pseudo-spectral)
# ----------------------------------------------------------------------------
class NS2D:
    def __init__(self, n, nu=1e-4, fhat=None, alpha_fric=0.0, k_fric=2):
        self.n = n
        self.nu = nu
        self.dx = L / n
        self.kx, self.ky = wavenumbers(n)
        self.k2, self.k2s = k2_grid(self.kx, self.ky)
        self.mask = ((np.abs(self.kx)[:, None] <= n / 3.0)
                     & (np.abs(self.ky)[None, :] <= n / 3.0))  # 2/3 rule
        self.fhat = 0.0 if fhat is None else fhat
        # large-scale linear friction: absorbs the 2D inverse-cascade condensate
        # so the run reaches a statistical steady state (a standard 2D-turbulence
        # device; it is a deviation from the pure NS reference and is reported).
        self.fric = (alpha_fric * (np.sqrt(self.k2) <= k_fric + 0.5)
                     if alpha_fric > 0 else 0.0)

    def psi(self, w):
        p = w / self.k2s
        p[0, 0] = 0.0
        return p

    def velocity(self, w):
        p = self.psi(w)
        ux = np.fft.irfft2(1j * self.ky[None, :] * p, s=(self.n, self.n))
        uy = np.fft.irfft2(-1j * self.kx[:, None] * p, s=(self.n, self.n))
        return ux, uy

    def nl(self, w):
        ux, uy = self.velocity(w)
        wx = np.fft.irfft2(1j * self.kx[:, None] * w, s=(self.n, self.n))
        wy = np.fft.irfft2(1j * self.ky[None, :] * w, s=(self.n, self.n))
        return self.mask * np.fft.rfft2(-(ux * wx + uy * wy))

    def rhs(self, w):
        return self.nl(w) - self.nu * self.k2 * w - self.fric * w + self.fhat

    def step(self, w, dt):
        k1 = self.rhs(w)
        k2 = self.rhs(w + 0.5 * dt * k1)
        k3 = self.rhs(w + 0.5 * dt * k2)
        k4 = self.rhs(w + dt * k3)
        return w + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def energy(self, w):
        ux, uy = self.velocity(w)
        return 0.5 * float(np.mean(ux * ux + uy * uy))

    def enstrophy(self, w):
        om = np.fft.irfft2(w, s=(self.n, self.n))
        return 0.5 * float(np.mean(om * om))


def shell_forcing(n, amp, seed):
    """Static real forcing with random phases, support 1 <= |k| <= 3."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) * L / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    modes = [(a, b) for a in range(-3, 4) for b in range(-3, 4)
             if 1.0 <= math.hypot(a, b) <= 3.0]
    f = np.zeros((n, n))
    for a, b in modes:
        f += np.cos(a * X + b * Y + rng.uniform(0.0, 2.0 * math.pi))
    f *= amp / math.sqrt(len(modes))
    return np.fft.rfft2(f)


def initial_vorticity(ns, seed, rms=0.3):
    rng = np.random.default_rng(seed + 1000)
    w0 = rng.standard_normal((ns.n, ns.n))
    wh = np.fft.rfft2(w0)
    low = ((np.abs(ns.kx)[:, None] <= 4) & (np.abs(ns.ky)[None, :] <= 4))
    wh[~low] = 0.0
    w0 = np.fft.irfft2(wh, s=(ns.n, ns.n))
    w0 *= rms / max(float(np.std(w0)), 1e-12)
    return np.fft.rfft2(w0)


def energy_spectrum(ns, w):
    """Shell-averaged kinetic energy spectrum E(k), sum_k E(k) = 0.5 <|u|^2>."""
    n = ns.n
    ux, uy = ns.velocity(w)
    uhx = np.fft.fft2(ux)
    uhy = np.fft.fft2(uy)
    ek = 0.5 * (np.abs(uhx) ** 2 + np.abs(uhy) ** 2) / n ** 4  # sum_k E(k) = 0.5<|u|^2>
    kxf = np.fft.fftfreq(n) * n
    kyf = np.fft.fftfreq(n) * n
    kmag = np.sqrt(kxf[:, None] ** 2 + kyf[None, :] ** 2)
    shell = np.rint(kmag).astype(int).ravel()
    sp = np.bincount(shell, weights=ek.ravel(), minlength=n // 2 + 1)
    return sp[:n // 2 + 1]  # corner modes above k=n/2 are not physical shells


def run_dns(n, T, amp, nu=1e-4, dt=None, seed=0, save_frac=0.25, verbose=True,
            alpha_fric=0.0, k_fric=2, refresh_T=1.0):
    ns = NS2D(n, nu, shell_forcing(n, amp, seed), alpha_fric=alpha_fric, k_fric=k_fric)
    dt = dt if dt is not None else ns.dx / 8.0
    w = initial_vorticity(ns, seed)
    steps = int(round(T / dt))
    hist = []
    spec = np.zeros(n // 2 + 1)
    nspec = 0
    every = max(1, steps // 100)
    refresh = max(1, int(round(refresh_T / dt))) if refresh_T > 0 else steps + 1
    t0 = time.perf_counter()
    rhs_prev = ns.rhs(w)
    for it in range(steps):
        if refresh_T > 0 and it > 0 and it % refresh == 0:
            ns.fhat = shell_forcing(n, amp, seed * 1000 + it)  # decorrelate forcing
        rhs = ns.rhs(w)          # AB2: one nonlinear evaluation per step
        w = w + dt * (1.5 * rhs - 0.5 * rhs_prev)
        rhs_prev = rhs
        if it % every == 0 or it == steps - 1:
            hist.append(((it + 1) * dt, ns.energy(w), ns.enstrophy(w)))
        if it >= int((1.0 - save_frac) * steps):
            spec += energy_spectrum(ns, w)
            nspec += 1
    wall = time.perf_counter() - t0
    spec /= max(nspec, 1)
    ux, uy = ns.velocity(w)
    umax = float(np.max(np.hypot(ux, uy)))
    hist = np.array(hist)
    if verbose:
        print(f"  DNS n={n:3d}  T={T:g}  dt={dt:.5f}  steps={steps:5d}  wall={wall:6.2f}s  "
              f"umax={umax:.3f}")
    return dict(n=n, ns=ns, w=w, ux=ux, uy=uy, dt=dt, steps=steps, wall=wall,
                hist=hist, spec=spec, umax=umax)


def stationarity(hist):
    """Relative drift of E and Z between the last two quarters of the run."""
    e = hist[:, 1]
    z = hist[:, 2]
    q = max(1, len(e) // 4)
    e_prev, e_last = e[-2 * q:-q].mean(), e[-q:].mean()
    z_prev, z_last = z[-2 * q:-q].mean(), z[-q:].mean()
    return abs(e_last - e_prev) / max(abs(e_prev), 1e-12), \
        abs(z_last - z_prev) / max(abs(z_prev), 1e-12)


def validate_dns(n, seed=0, nsteps=20):
    """Inviscid energy/enstrophy conservation + discrete divergence-free check."""
    ns = NS2D(n, nu=0.0, fhat=None)
    w = initial_vorticity(ns, seed, rms=0.2)
    dt = 0.2 * ns.dx / max(ns.energy(w) ** 0.5, 1e-3)
    e0, z0 = ns.energy(w), ns.enstrophy(w)
    for _ in range(nsteps):
        w = ns.step(w, dt)
    e1, z1 = ns.energy(w), ns.enstrophy(w)
    ux, uy = ns.velocity(w)
    div = np.fft.irfft2(1j * ns.kx[:, None] * np.fft.rfft2(ux)
                       + 1j * ns.ky[None, :] * np.fft.rfft2(uy), s=(n, n))
    scale = float(np.max(np.hypot(ux, uy))) / ns.dx
    return dict(de=abs(e1 - e0) / max(e0, 1e-12),
                dz=abs(z1 - z0) / max(z0, 1e-12),
                div=float(np.max(np.abs(div))) / max(scale, 1e-12),
                dpow=dt)


def compare_grids(T, amp, seed=0, frac=0.25, alpha_fric=0.2):
    print(f"\n[grid convergence] same physical time T={T:g}, same forcing, "
          f"nu=1e-4, large-scale friction alpha={alpha_fric} (k<=2)")
    runs = {}
    for n in (64, 128, 256):
        runs[n] = run_dns(n, T, amp, seed=seed, save_frac=frac,
                          alpha_fric=alpha_fric)
    print("   k    E64(E)      E128(E)     E256(E)     rel(64-128)  rel(256-128)")
    for k in range(1, 7):
        a = runs[64]["spec"][k]
        b = runs[128]["spec"][k]
        c = runs[256]["spec"][k]
        r1 = abs(a - b) / max(abs(b), 1e-30)
        r2 = abs(c - b) / max(abs(b), 1e-30)
        print(f"  {k:2d}  {a:10.3e}  {b:10.3e}  {c:10.3e}  {r1:11.3f}  {r2:11.3f}")
    for n in (64, 128, 256):
        h = runs[n]["hist"]
        print(f"   n={n:3d}: E={h[-1,1]:.4e}  Z={h[-1,2]:.4e}  "
              f"umax={runs[n]['umax']:.3f}  wall={runs[n]['wall']:.1f}s")
    return runs


# ----------------------------------------------------------------------------
# Gaussian filtering and SGS stress
# ----------------------------------------------------------------------------
def gaussian_filter(field, n, delta):
    """Spectral Gaussian: transfer exp(-k^2 Delta^2 / 24) (LES convention)."""
    kx, ky = wavenumbers(n)
    G = np.exp(-(kx[:, None] ** 2 + ky[None, :] ** 2) * delta ** 2 / 24.0)
    return np.fft.irfft2(G * np.fft.rfft2(field), s=(n, n))


def sgs_stress(ux, uy, n, delta):
    uxb = gaussian_filter(ux, n, delta)
    uyb = gaussian_filter(uy, n, delta)
    txx = gaussian_filter(ux * ux, n, delta) - uxb * uxb
    txy = gaussian_filter(ux * uy, n, delta) - uxb * uyb
    tyy = gaussian_filter(uy * uy, n, delta) - uyb * uyb
    return uxb, uyb, np.stack([txx, txy, tyy], axis=-1)


def patch_features(uxb, uyb, p=4):
    """4x4 resolved-velocity patch x 2 components = 32-D per cell."""
    offs = np.arange(-(p // 2), p // 2)  # -2,-1,0,1 for p=4
    feats = []
    for u in (uxb, uyb):
        for di in offs:
            for dj in offs:
                feats.append(np.roll(np.roll(u, -di, axis=0), -dj, axis=1))
    return np.stack(feats, axis=-1).reshape(-1, 2 * p * p)


# ----------------------------------------------------------------------------
# kernel regression
# ----------------------------------------------------------------------------
def sqdist(A, B, chunk=1024):
    out = np.empty((len(A), len(B)))
    b2 = np.einsum("ij,ij->i", B, B)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        out[s:s + chunk] = (np.einsum("ij,ij->i", a, a)[:, None] + b2[None, :]
                            - 2.0 * a @ B.T)
    return np.maximum(out, 0.0)


def nw_d2(D2, Tt, beta, cutoff=28.0, want_retained=False):
    """Nadaraya-Watson from precomputed squared distances + exp(-cutoff) pruning."""
    W = -beta * D2
    keep = W >= -cutoff
    empty = ~keep.any(axis=1)
    if empty.any():
        j = D2[empty].argmin(axis=1)
        keep[np.where(empty)[0], j] = True  # fall back to the nearest neighbour
    Wk = np.where(keep, W, -np.inf)
    m = Wk.max(axis=1, keepdims=True)
    if keep.mean() < 0.15:  # pruned kernel: exponentiate only the retained entries
        rows, cols = np.nonzero(keep)
        vals = np.exp(W[rows, cols] - m[rows, 0])
        den = np.bincount(rows, weights=vals, minlength=len(D2))
        pred = np.empty((len(D2), Tt.shape[1]))
        for c in range(Tt.shape[1]):
            pred[:, c] = np.bincount(rows, weights=vals * Tt[cols, c],
                                    minlength=len(D2)) / den
    else:
        E = np.exp(Wk - m)
        pred = (E @ Tt) / np.maximum(E.sum(axis=1, keepdims=True), 1e-300)
    if want_retained:
        return pred, keep.mean(axis=1)
    return pred


def nw_predict(Xq, Xt, Tt, beta, cutoff=28.0, want_retained=False):
    preds, ret = [], []
    for s in range(0, len(Xq), 512):
        D2 = sqdist(Xq[s:s + 512], Xt)
        if want_retained:
            p, r = nw_d2(D2, Tt, beta, cutoff, want_retained=True)
            ret.append(r)
        else:
            p = nw_d2(D2, Tt, beta, cutoff)
        preds.append(p)
    pred = np.concatenate(preds)
    if want_retained:
        return pred, np.concatenate(ret)
    return pred


def rel_err(pred, true):
    num = np.linalg.norm(pred - true, axis=1)
    den = np.linalg.norm(true, axis=1)
    rat = num / np.maximum(den, 1e-12)
    agg = math.sqrt(float((num ** 2).sum()) / max(float((den ** 2).sum()), 1e-300))
    return dict(mean=float(rat.mean()), median=float(np.median(rat)),
                p90=float(np.percentile(rat, 90)), agg=agg)


def choose_beta(X, T, betas, folds=5, max_points=2500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[:max_points]
    Xs, Ts = X[idx], T[idx]
    fold = np.array_split(np.random.default_rng(seed + 1).permutation(len(Xs)), folds)
    scores = []
    for beta in betas:
        errs = []
        for f in range(folds):
            val = fold[f]
            tr = np.concatenate([fold[g] for g in range(folds) if g != f])
            D2 = sqdist(Xs[val], Xs[tr])
            errs.append(rel_err(nw_d2(D2, Ts[tr], beta), Ts[val])["mean"])
        scores.append(float(np.mean(errs)))
    best = int(np.argmin(scores))
    return float(betas[best]), float(scores[best]), np.array(scores)


def smagorinsky(uxb, uyb, tau, n, delta, train, test):
    kx, ky = wavenumbers(n)
    dx = np.fft.irfft2(1j * kx[:, None] * np.fft.rfft2(uxb), s=(n, n))
    dy = np.fft.irfft2(1j * ky[None, :] * np.fft.rfft2(uxb), s=(n, n))
    ex = np.fft.irfft2(1j * kx[:, None] * np.fft.rfft2(uyb), s=(n, n))
    ey = np.fft.irfft2(1j * ky[None, :] * np.fft.rfft2(uyb), s=(n, n))
    Sxx, Syy, Sxy = dx, ey, 0.5 * (dy + ex)
    Smag = np.sqrt(2.0 * (Sxx ** 2 + Syy ** 2 + 2.0 * Sxy ** 2))
    A = (-2.0 * delta ** 2 * Smag)[..., None] * np.stack([Sxx, Sxy, Syy], axis=-1)
    A = A.reshape(-1, 3)
    tau_f = tau.reshape(-1, 3)
    C = float((A[train] * tau_f[train]).sum() / (A[train] * A[train]).sum())
    pred = C * A
    return pred, C


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--alpha-fric", type=float, default=0.2)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dns-only", action="store_true")
    ap.add_argument("--no-gcm", action="store_true")
    ap.add_argument("--gcm-T", type=float, default=5.0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.T = min(args.T, 5.0)
        args.no_gcm = True
    n = args.n

    print("=" * 76)
    print("J-31 reduced-scale SGS LES closure experiment")
    print(f"grid n x n = {n} x {n} ; library N = {n*n} cells ; features = 32-D")
    print(f"REDUCED SCALE: the paper uses N = 2^20 = 1,048,576 patches in R^32")
    print("=" * 76)

    # ---- DNS validation -----------------------------------------------------
    print("\n[validation] inviscid conservation + divergence (20 RK4 steps, nu=0)")
    v = validate_dns(n, seed=args.seed)
    ok_e = v["de"] < 1e-6
    ok_z = v["dz"] < 1e-6
    ok_d = v["div"] < 1e-6
    print(f"  energy rel drift      = {v['de']:.3e}   {'PASS' if ok_e else 'FAIL'}")
    print(f"  enstrophy rel drift   = {v['dz']:.3e}   {'PASS' if ok_z else 'FAIL'}")
    print(f"  max|div u| / |grad u| = {v['div']:.3e}   {'PASS' if ok_d else 'FAIL'}")

    # ---- DNS production run -------------------------------------------------
    print(f"\n[DNS] {n}^2 pseudo-spectral 2D NS, nu=1e-4, 2/3 dealiasing, "
          f"forcing k in [1,3], amp={args.amp}")
    dns = run_dns(n, args.T, args.amp, dt=args.dt, seed=args.seed,
                  alpha_fric=args.alpha_fric)
    h = dns["hist"]
    print(f"  E(t): {h[0,1]:.4e} -> {h[len(h)//2,1]:.4e} -> {h[-1,1]:.4e}")
    print(f"  Z(t): {h[0,2]:.4e} -> {h[len(h)//2,2]:.4e} -> {h[-1,2]:.4e}")
    de, dz = stationarity(h)
    print(f"  stationarity drift (last two quarters): E {de*100:.2f}%  Z {dz*100:.2f}%")
    print("  E(k) k=1..8: " + " ".join(f"{dns['spec'][k]:.3e}" for k in range(1, 9)))

    if not args.no_gcm:
        compare_grids(args.gcm_T, args.amp, seed=args.seed, alpha_fric=args.alpha_fric)

    if args.dns_only:
        return

    # ---- filtering + SGS stress + features ---------------------------------
    ux, uy = dns["ux"], dns["uy"]
    delta = 4.0 * (L / n)
    uxb, uyb, tau = sgs_stress(ux, uy, n, delta)
    X = patch_features(uxb, uyb, p=4)
    T = tau.reshape(-1, 3)
    print(f"\n[SGS] Gaussian filter Delta=4 cells = {delta:.4f} ; "
          f"tau = (xx,xy,yy) ; tau rms = {np.sqrt((T**2).mean(0))}")

    # sanity checks on the filter
    chk_const = np.max(np.abs(gaussian_filter(np.ones((n, n)), n, delta) - 1.0))
    kx, ky = wavenumbers(n)
    G = np.exp(-(kx[:, None] ** 2 + ky[None, :] ** 2) * delta ** 2 / 24.0)
    print(f"  filter check: max|G(const)-1| = {chk_const:.2e} "
          f"({'PASS' if chk_const < 1e-10 else 'FAIL'}), G(0)={G[0,0]:.6f}, "
          f"G(Nyquist)={G[n//2,0]:.3e}")

    # ---- 90/10 split --------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n * n)
    ntr = int(round(0.9 * n * n))
    tr, te = idx[:ntr], idx[ntr:]
    mu = X[tr].mean(axis=0)
    sd = X[tr].std(axis=0) + 1e-12
    Xtr = (X[tr] - mu) / sd
    Xte = (X[te] - mu) / sd
    Ttr, Tte = T[tr], T[te]
    print(f"\n[split] train {len(tr)}  held-out {len(te)} (90/10, seeded) ; "
          f"features standardised with train stats")

    # ---- beta by 5-fold CV ---------------------------------------------------
    betas = np.logspace(-2, 2, 17)
    t0 = time.perf_counter()
    beta, cvs, curve = choose_beta(Xtr, Ttr, betas, seed=args.seed)
    print(f"[CV] 5-fold over {len(betas)} betas on up to 2500 train points "
          f"({time.perf_counter()-t0:.1f}s)")
    print(f"  beta* = {beta:.4g}   cv relative error = {cvs:.4f}")
    print("  cv curve (beta: err), every 5th: "
          + "  ".join(f"{betas[i]:.2g}:{curve[i]:.3f}" for i in range(0, len(betas), 5)))

    # ---- kernel query -------------------------------------------------------
    t0 = time.perf_counter()
    pred_k, ret_k = nw_predict(Xte, Xtr, Ttr, beta, want_retained=True)
    dt_k = time.perf_counter() - t0
    # timing: 5 repeats of the full query (distance + kernel + cutoff), take min
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        nw_predict(Xte, Xtr, Ttr, beta)
        times.append(time.perf_counter() - t0)
    ms_per_q = min(times) / len(te) * 1e3
    err_k = rel_err(pred_k, Tte)
    print(f"\n[kernel] beta*={beta:.4g}, cutoff exp(-28) "
          f"(beta*d^2 <= 28 -> L2 ball r <= {math.sqrt(28/beta):.3f})")
    print(f"  mean relative L2 error = {err_k['mean']:.4f}  "
          f"(median {err_k['median']:.4f}, p90 {err_k['p90']:.4f})")
    print(f"  aggregate ||e||/||tau|| = {err_k['agg']:.4f}")
    print(f"  retained fraction = {100*ret_k.mean():.3f}%  "
          f"(discarded {100*(1-ret_k.mean()):.3f}%)")
    print(f"  latency = {ms_per_q:.3f} ms/query  ({1e3/ms_per_q:.1f} queries/s), "
          f"1 thread, {len(te)} held-out queries")
    print(f"  (unoptimised full query once: {dt_k*1e3/len(te):.3f} ms/query)")

    # ---- kernel implementation check (brute force) --------------------------
    D2s = sqdist(Xte[:64], Xtr[:512])
    pred_vec = nw_d2(D2s, Ttr[:512], beta)
    pred_ref = np.array([
        (lambda d: (lambda sel: (lambda w: (w @ Ttr[:512][sel]) / w.sum())(
            np.exp(-beta * d[sel])))(d * beta <= 28.0)
         if np.any(d * beta <= 28.0) else Ttr[:512][np.argmin(d)])(D2s[i])
        for i in range(64)])
    kdiff = float(np.max(np.abs(pred_vec - pred_ref)))
    keep_cnt = int((D2s[0] * beta <= 28.0).sum())
    keep_impl = int(nw_d2(D2s[:1], Ttr[:512], beta, want_retained=True)[1][0] * 512)
    print(f"  kernel check: max|vectorised-brute| = {kdiff:.2e} "
          f"({'PASS' if kdiff < 1e-10 else 'FAIL'}); "
          f"cutoff kept {keep_impl}/{keep_cnt} "
          f"({'PASS' if abs(keep_impl-keep_cnt) <= 1 else 'FAIL'})")

    # ---- baselines ----------------------------------------------------------
    pred_s, C = smagorinsky(uxb, uyb, tau, n, delta, tr, te)
    err_s = rel_err(pred_s[te], Tte)
    err_0 = rel_err(np.zeros_like(Tte), Tte)
    A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    coef = np.linalg.lstsq(A, Ttr, rcond=None)[0]
    pred_l = np.hstack([Xte, np.ones((len(Xte), 1))]) @ coef
    err_l = rel_err(pred_l, Tte)
    print("\n[baselines] (same split, mean relative L2 error)")
    print(f"  Smagorinsky (C_s^2={C:.4g}, C_s={math.sqrt(max(C,0)):.4g}): "
          f"mean {err_s['mean']:.4f}  agg {err_s['agg']:.4f}")
    print(f"  zero model               : mean {err_0['mean']:.4f}  agg {err_0['agg']:.4f}")
    print(f"  linear LS map (32-D)     : mean {err_l['mean']:.4f}  agg {err_l['agg']:.4f}")

    # ---- shuffled-label control --------------------------------------------
    perm = np.random.default_rng(args.seed + 7).permutation(len(Ttr))
    pred_sh = nw_predict(Xte, Xtr, Ttr[perm], beta)
    err_sh = rel_err(pred_sh, Tte)
    print(f"\n[control] shuffled tau labels: mean {err_sh['mean']:.4f}  "
          f"agg {err_sh['agg']:.4f}  (expected ~1)")

    # ---- error vs N ---------------------------------------------------------
    print("\n[error vs N] beta re-CV'd on each subset; same held-out set")
    print("      N    beta*     mean err   retained %   ms/query")
    for N in (1024, 4096, len(Xtr)):
        Xn, Tn = Xtr[:N], Ttr[:N]
        b_n, _, _ = choose_beta(Xn, Tn, betas, max_points=min(N, 2000), seed=args.seed)
        tt = []
        for _ in range(3):
            t0 = time.perf_counter()
            p_n, r_n = nw_predict(Xte, Xn, Tn, b_n, want_retained=True)
            tt.append(time.perf_counter() - t0)
        t_n = min(tt) / len(te) * 1e3
        e_n = rel_err(p_n, Tte)
        tag = (f" (full train; 16k requested, 90% split caps at {len(Xtr)})"
               if N == len(Xtr) else "")
        print(f"  {N:6d}  {b_n:.4g}   {e_n['mean']:.4f}     {100*r_n.mean():7.3f}     "
              f"{t_n:.3f}{tag}")

    # ---- pass criterion -----------------------------------------------------
    passes = (err_k["mean"] <= err_s["mean"]) and (ret_k.mean() < 0.01) and (ms_per_q < 1.0)
    print("\n[pass criterion, inferred] kernel err <= Smagorinsky AND "
          "retained < 1% AND < 1 ms/query")
    print(f"  kernel {err_k['mean']:.4f} <= Smag {err_s['mean']:.4f}: "
          f"{err_k['mean'] <= err_s['mean']}   retained {100*ret_k.mean():.3f}% < 1%: "
          f"{ret_k.mean() < 0.01}   {ms_per_q:.3f} ms < 1 ms: {ms_per_q < 1.0}")
    print(f"  ==> {'PASS' if passes else 'FAIL'}")
    print("=" * 76)


if __name__ == "__main__":
    main()
