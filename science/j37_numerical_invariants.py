"""J-37 / INVARIANTS-NUMERIQUES-VRAM -- the numerical invariants, verified on CPU.

What this machine CAN check: the L_inf = 0 claims and the error bounds.
What it CANNOT: the GPU speedups (T4 measurements) -- no GPU here, said honestly.
  MLA absorption: score with absorbed query == standard score (exact)
  Chunked cross-entropy: same loss as full, residual vs fp64 reference
  INT4 KV-cache: |Delta|_inf <= S/2 (the paper's bound), bandwidth ratio 8x
  Blelloch associative scan: log-formula == sequential recurrence
  Min-P sort-free mask: identical to the sorted-threshold mask (exact)
  RoPE phasor: complex product == cos/sin rotation matrix
  Amdahl: S_global of the paper's decomposition
"""
import numpy as np

rng = np.random.default_rng(0)

# ---------- 1. MLA matrix absorption ----------
n, d, dc = 100, 16, 8
q = rng.standard_normal((1, d))
c = rng.standard_normal((n, dc))          # latent KV
W_UK = rng.standard_normal((dc, d))       # K = c @ W_UK
K = c @ W_UK
score_std = (q @ K.T) / np.sqrt(d)
q_abs = q @ W_UK.T                       # absorbed query (1, dc)
score_abs = (q_abs @ c.T) / np.sqrt(d)
print(f"MLA   max |score_std - score_abs| = {np.abs(score_std - score_abs).max():.2e}  "
      f"(KV stored as {dc} latents instead of {d} per head)")

# ---------- 2. Chunked cross-entropy ----------
N, V, C = 512, 2000, 128
H = rng.standard_normal((N, V // 16))
W = rng.standard_normal((V // 16, V))
y = rng.integers(0, V, N)
Z = H @ W
lse = lambda z: np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)) + z.max(1)
loss_full = (lse(Z) - Z[np.arange(N), y]).mean()
acc = 0.0
for k in range(0, N, C):
    Zk = Z[k:k+C]
    acc += (lse(Zk) - Zk[np.arange(len(Zk)), y[k:k+C]]).sum()
loss_chunk = acc / N
ref = (lse(Z.astype(np.float64)) - Z.astype(np.float64)[np.arange(N), y]).mean()
print(f"CE    full={loss_full:.12f}  chunked={loss_chunk:.12f}  vs fp64 ref={ref:.12f}  "
      f"|chunk-ref|={abs(loss_chunk-ref):.2e}  peak logits {N*V} -> {C*V} ({N/C:.0f}x)")

# ---------- 3. INT4 KV-cache bound ----------
KV = rng.standard_normal((4, 256, 32))
S = (KV.max(-1) - KV.min(-1)) / 15
Q = np.clip(np.round((KV - KV.min(-1, keepdims=True)) / S[..., None]), 0, 15)
K_deq = Q * S[..., None] + KV.min(-1, keepdims=True)
err = np.abs(KV - K_deq).max(-1)
print(f"INT4  max |Delta| = {err.max():.4f}   bound S/2 = {(S/2).max():.4f}   "
      f"holds={bool((err <= S/2 + 1e-9).all())}   bytes {KV.itemsize} -> 0.5 (8x bandwidth)")

# ---------- 4. Blelloch scan == sequential recurrence ----------
T = 1000
a = rng.uniform(0.5, 1.5, T)
u = rng.standard_normal(T)
h_seq = np.empty(T)
h = 0.0
for t in range(T):
    h = a[t] * h + u[t]
    h_seq[t] = h
la = np.cumsum(np.log(a))
h_log = np.exp(la) * np.cumsum(u * np.exp(-la))
print(f"SCAN  max |sequential - log-formula| = {np.abs(h_seq - h_log).max():.2e}")

# ---------- 5. Min-P sort-free mask ----------
x = rng.standard_normal(10000) * 3
p = np.exp(x - x.max()); p /= p.sum()
pbase = 0.1
mask_free = p >= pbase * p.max()
order = np.argsort(-p)
thr = pbase * p.max()
mask_sorted = np.zeros_like(mask_free)
mask_sorted[order[p[order] >= thr]] = True
print(f"MINP  masks identical: {bool((mask_free == mask_sorted).all())}   kept {mask_free.sum()}/{len(p)}")

# ---------- 6. RoPE phasor ----------
x = rng.standard_normal((64, 8))
theta = rng.uniform(0, 6.28, 4)          # one angle per pair
cs, sn = np.cos(theta), np.sin(theta)
xe, xo = x[:, 0::2], x[:, 1::2]
rot = np.empty_like(x)
rot[:, 0::2] = xe * cs - xo * sn
rot[:, 1::2] = xe * sn + xo * cs
ph = (xe + 1j * xo) * np.exp(1j * theta)
rot_c = np.empty_like(x)
rot_c[:, 0::2], rot_c[:, 1::2] = ph.real, ph.imag
print(f"ROPE  max |matrix - phasor| = {np.abs(rot - rot_c).max():.2e}")

# ---------- 7. Amdahl ----------
S = 1 / (0.35/2.01 + 0.45/1.42 + 0.10/5.39 + 0.10/3.39)
print(f"AMDAHL  S_global = {S:.4f}  (paper claims 1.85x)")

print("\nNOT verifiable here: the GPU speedups (2.32x..452.61x on Tesla T4) -- no GPU on this machine.")
