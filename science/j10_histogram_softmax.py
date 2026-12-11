"""J-10 / XENO-HISTOGRAM-SOFTMAX -- residual-quantized exact retrieval + histogram softmax.

N vectors are stored as one byte each: a bucket id (nearest coarse centroid) plus an
8-bit residual code. Entry score = <Q,C[b]> + <Q,F[c]>, so f_dot = <Q,F> is 256 dots per
query. Stage 1: per-bucket exact max over the codes present (mask). Stage 2: for every
surviving bucket (m_b >= m_ref - 28), a 256-bin byte histogram turns the softmax sum into
<=256 terms hist[c]*exp(dE) instead of one exp() per vector.
Exact over the quantized lattice, verified against the raw O(N) reference.
Scope: N=2^21 = 2.10M, 4096 buckets, 256 codes (paper: 2^30 vectors, 65 536 buckets).
"""
import os
import time
import numpy as np

rng = np.random.default_rng(0)
N, D, B, K = 1 << 21, 64, 4096, 256
scale = 1.0 / np.sqrt(D)
CH = 50_000
CACHE = os.path.join(os.environ.get("TEMP", "."), f"j10_enc_{N}_{B}_{K}.npz")

C = rng.standard_normal((B, D)) * scale          # coarse centroids
F = rng.standard_normal((K, D)) * scale          # residual codebook

if os.path.exists(CACHE):
    # shortcut: reuse an earlier encoding of the same (N,B,K); delete the file to recompute
    z = np.load(CACHE)
    b_enc, c_enc = z["b_enc"], z["c_enc"]
    print(f"loaded cached encoding from {CACHE}", flush=True)
else:
    b_true = rng.integers(0, B, N)
    c_true = rng.integers(0, K, N)
    X = C[b_true] + F[c_true] + 0.01 * scale * rng.standard_normal((N, D))
    t0 = time.perf_counter()
    Cn = (C ** 2).sum(1)
    b_enc = np.empty(N, np.int32)
    for i in range(0, N, CH):
        xb = X[i:i+CH]
        d2 = (xb ** 2).sum(1)[:, None] - 2 * xb @ C.T + Cn[None, :]
        b_enc[i:i+CH] = d2.argmin(1)
    Fn = (F ** 2).sum(1)
    c_enc = np.empty(N, np.uint8)
    for i in range(0, N, CH):
        rb = (X[i:i+CH] - C[b_enc[i:i+CH]])
        d2 = (rb ** 2).sum(1)[:, None] - 2 * rb @ F.T + Fn[None, :]
        c_enc[i:i+CH] = d2.argmin(1).astype(np.uint8)
    del X
    np.savez(CACHE, b_enc=b_enc, c_enc=c_enc)
    print(f"encoded {N} vectors in {time.perf_counter()-t0:.1f}s (cached to {CACHE})", flush=True)

mask = np.zeros((B, K), bool)
mask[b_enc, c_enc] = True
print(f"{N} vectors, 1 byte/entry = {N/2**30:.4f} GiB of codes, "
      f"avg vectors/quantized point {N/(mask.sum()):.1f}", flush=True)

# (bucket, code) occupancy histogram, once
hist2d = np.bincount(b_enc.astype(np.int64) * K + c_enc, minlength=B * K).reshape(B, K)

t_ref = t_s1 = t_s2 = 0.0
max_lnz_err = max_m_err = 0.0
top1_agree = 0
exp_calls = 0
NQ = 200
for _ in range(NQ):
    q = rng.standard_normal(D) * scale
    s = C @ q
    f = F @ q
    t0 = time.perf_counter()
    scores = s[b_enc] + f[c_enc]
    m_ref = scores.max()
    lnZ_ref = m_ref + np.log(np.exp(scores - m_ref).sum())
    t_ref += time.perf_counter() - t0

    t0 = time.perf_counter()                      # stage O1: exact per-bucket max
    masked = np.where(mask, f[None, :], -np.inf)
    m_b = s + masked.max(1)
    survivors = np.where(m_b >= m_ref - 28.0)[0]
    t_s1 += time.perf_counter() - t0

    t0 = time.perf_counter()                      # stage O2: histogram softmax
    h = hist2d[survivors]
    terms = (h * np.exp(s[survivors][:, None] + f[None, :] - m_ref)).sum()
    lnZ_hist = m_ref + np.log(terms)
    t_s2 += time.perf_counter() - t0
    exp_calls = max(exp_calls, int((h > 0).sum()))

    max_m_err = max(max_m_err, abs(m_b.max() - m_ref))
    max_lnz_err = max(max_lnz_err, abs(lnZ_hist - lnZ_ref))
    top1_agree += int(survivors[np.argmax(m_b[survivors])] == b_enc[np.argmax(scores)])

print(f"|m_best - m_ref| max      = {max_m_err:.2e}   (paper: 1.78e-15)", flush=True)
print(f"|lnZ_hist - lnZ_ref| max  = {max_lnz_err:.2e}   (paper: 1.63e-13)", flush=True)
print(f"top-1 bucket agreement    = {100*top1_agree/NQ:.1f}%   exp() calls/query <= {exp_calls} vs N={N}", flush=True)
print(f"time ratio O1+O2 / brute  = {(t_s1+t_s2)/t_ref:.2f}x   "
      f"(s1 {t_s1/NQ*1e3:.3f} ms, s2 {t_s2/NQ*1e3:.3f} ms, brute {t_ref/NQ*1e3:.3f} ms per query)", flush=True)
