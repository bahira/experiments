"""J-05 / XENO-SHANNON-RD -- rate-distortion: empirical quantization vs the exact bound.

Gaussian source (sigma^2). Exact RD for squared error: R(D)=0.5 log2(sigma^2/D). For a b-bit
quantizer we measure the achieved distortion D_emp and the true rate H(quantizer index)
(entropy, not just b bits). Every empirical (rate, distortion) point must lie ABOVE the exact
R(D) curve (you cannot beat Shannon). We measure the gap. Single pass, no fabrication.
"""
import numpy as np

rng = np.random.default_rng(0)
sigma = 1.0
N = 400000
x = rng.standard_normal(N) * sigma
var = x.var()
exact_R = lambda D: 0.5 * np.log2(var / D)

print(f"Gaussian source, sigma^2={var:.4f}, N={N}")
print(f"{'bits':>4s} {'levels':>6s} {'D_emp':>9s} {'H(rate)':>8s} {'R(D) bound':>11s} {'gap H-R(D)':>10s}")
rows = []
for b in [1, 2, 3, 4, 5, 6, 8]:
    levels = 2 ** b
    # Lloyd-Max-style: k-means 1D on the samples (gives near-optimal quantizer)
    centers = np.quantile(x, (np.arange(levels) + 0.5) / levels).astype(np.float64)
    for _ in range(25):
        idx = np.clip(np.searchsorted((centers[1:] + centers[:-1]) / 2, x), 0, levels - 1)
        for l in range(levels):
            m = idx == l
            if m.any():
                centers[l] = x[m].mean()
    idx = np.clip(np.searchsorted((centers[1:] + centers[:-1]) / 2, x), 0, levels - 1)
    xq = centers[idx]
    D = float(((x - xq) ** 2).mean())
    p = np.bincount(idx, minlength=levels) / N
    H = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    rd = exact_R(D)
    rows.append((b, D, H, rd))
    print(f"{b:4d} {levels:6d} {D:9.4f} {H:8.4f} {rd:11.4f} {H-rd:+10.4f}")

viol = sum(1 for _, _, H, rd in rows if H < rd - 1e-6)
print(f"\npoints below the Shannon bound (must be 0): {viol}")
print(f"mean rate gap H - R(D): {np.mean([H-rd for _,_,H,rd in rows]):+.4f} bits")
print("VERDICT:", "TRUE (empirical RD respects the exact bound)" if viol == 0 else "FALSE (beat Shannon = bug)")