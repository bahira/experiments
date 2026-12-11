# %% [markdown]
# # J-37 on a Tesla T4 -- reproducing the GPU latency table
# Source paper: *Invariants numériques, réduction de VRAM et compilateurs auto-falsifiants*.
# Its speedups were measured on a **T4**, so this is the one place they can be checked.
# Each section measures a speedup **and** its numerical invariant (L_inf residual).
#
# Runtime: GPU (Runtime > Change runtime type > T4 GPU). At the end, copy the block
# between the `===== PASTE BACK =====` markers and send it.

# %%
import subprocess, torch
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
print("torch", torch.__version__)
assert torch.cuda.is_available(), "no GPU: set Runtime > Change runtime type > T4 GPU"
dev = torch.device("cuda")
RESULTS = {}

def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

# %% [markdown]
# ## 1. Parallel scan (SSM / Mamba) vs sequential recurrence
# Paper: 37.578 ms -> 0.0830 ms (452.61x), L_inf = 2.24e-5.

# %%
T = 1 << 16
a = torch.rand(T, device=dev) + 0.5
u = torch.randn(T, device=dev)

def seq_scan():
    h = torch.zeros((), device=dev)
    out = torch.empty(T, device=dev)
    for t in range(T):
        h = a[t] * h + u[t]
        out[t] = h
    return out

def par_scan():
    la = torch.cumsum(torch.log(a), 0)
    return torch.exp(la) * torch.cumsum(u * torch.exp(-la), 0)

h1, h2 = seq_scan(), par_scan()
res_scan = (h1 - h2).abs().max().item()
t_seq, t_par = bench(seq_scan, iters=3, warmup=1), bench(par_scan)
RESULTS["scan"] = t_seq / t_par
print(f"L_inf |seq - scan| = {res_scan:.2e}   seq {t_seq:.3f} ms   scan {t_par:.4f} ms   "
      f"speedup {t_seq/t_par:.1f}x  (paper: 452.61x)")

# %% [markdown]
# ## 2. Min-P sampling: sort-free mask vs torch.sort
# Paper: 3.39x, L_inf = 0.00 (identical semantics).

# %%
V = 1 << 17
x = torch.randn(V, device=dev) * 3
p = torch.softmax(x, 0)
pbase = 0.1

def mask_sorted():
    ps, idx = torch.sort(p, descending=True)
    keep = ps >= pbase * ps[0]
    m = torch.zeros_like(p, dtype=torch.bool)
    m[idx[keep]] = True
    return m

def mask_free():
    return p >= pbase * p.max()

same = bool((mask_sorted() == mask_free()).all())
t_s, t_f = bench(mask_sorted), bench(mask_free)
RESULTS["minp"] = t_s / t_f
print(f"masks identical: {same}   sort {t_s*1e3:.2f} us   sort-free {t_f*1e3:.2f} us   "
      f"speedup {t_s/t_f:.2f}x  (paper: 3.39x)")

# %% [markdown]
# ## 3. Tree attention (speculative decoding) vs per-branch passes
# Paper: 10.037 ms -> 0.5678 ms (17.68x) at 16 tokens / 8 branches. Here a bigger tree
# (64 branches x 16 deep) so the comparison is not dominated by noise.

# %%
B, Depth, d = 64, 16, 64
Ttree = B * Depth
q = torch.randn(Ttree, d, device=dev)
k = torch.randn(Ttree, d, device=dev)
v = torch.randn(Ttree, d, device=dev)

# ancestor mask: within a branch, causal
M = torch.full((Ttree, Ttree), float("-inf"), device=dev)
for b in range(B):
    lo = b * Depth
    M[lo:lo+Depth, lo:lo+Depth] = torch.triu(torch.full((Depth, Depth), float("-inf"), device=dev), 1)

def tree_attn():
    s = q @ k.T / d**0.5 + M
    w = torch.softmax(s, -1)
    return w @ v

def naive_branches():
    outs = []
    for b in range(B):
        lo = b * Depth
        qb, kb, vb = q[lo:lo+Depth], k[lo:lo+Depth], v[lo:lo+Depth]
        s = qb @ kb.T / d**0.5
        s = s + torch.triu(torch.full((Depth, Depth), float("-inf"), device=dev), 1)
        outs.append(torch.softmax(s, -1) @ vb)
    return torch.cat(outs)

res_tree = (tree_attn() - naive_branches()).abs().max().item()
t_naive, t_tree = bench(naive_branches, iters=20), bench(tree_attn)
RESULTS["tree"] = t_naive / t_tree
print(f"L_inf tree vs branches = {res_tree:.2e}   naive {t_naive*1e3:.3f} ms   tree {t_tree*1e3:.3f} ms   "
      f"speedup {t_naive/t_tree:.2f}x  (paper: 17.68x)")

# %% [markdown]
# ## 4. Triton fused Residual + RMSNorm vs eager
# Paper: 0.257 ms -> 0.0477 ms (5.39x), L_inf = 4.77e-7.

# %%
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused(X, R, OX, ON, N_COLS, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N_COLS
        ptr = row * N_COLS + offs
        x = tl.load(X + ptr, mask=mask, other=0.0)
        r = tl.load(R + ptr, mask=mask, other=0.0)
        xn = x + r
        tl.store(OX + ptr, xn, mask=mask)
        var = tl.sum(xn * xn, 0) / N_COLS
        tl.store(ON + ptr, xn * tl.rsqrt(var + eps), mask=mask)

    rows, cols = 4096, 1024
    X = torch.randn(rows, cols, device=dev)
    R = torch.randn(rows, cols, device=dev)
    OX = torch.empty_like(X)
    ON = torch.empty_like(X)
    BLOCK = triton.next_power_of_2(cols)

    def fused():
        _fused[(rows,)](X, R, OX, ON, cols, 1e-6, BLOCK=BLOCK)

    def eager():
        xn = X + R
        return xn, xn * torch.rsqrt(xn.pow(2).mean(-1, keepdim=True) + 1e-6)

    fused()
    ex, en = eager()
    res_norm = max((OX - ex).abs().max().item(), (ON - en).abs().max().item())
    t_e, t_t = bench(eager), bench(fused)
    RESULTS["rmsnorm"] = t_e / t_t
    print(f"L_inf fused vs eager = {res_norm:.2e}   eager {t_e*1e3:.4f} ms   triton {t_t*1e3:.4f} ms   "
          f"speedup {t_e/t_t:.2f}x  (paper: 5.39x)")
except ImportError as exc:
    print("triton not available:", exc)

# %% [markdown]
# ## 5. Amdahl decomposition with the measured numbers
# Paper: 1.85x global from 35% attention (2.01x), 45% MLP (1.42x), 10% norm (5.39x), 10% sampling (3.39x).

# %%
def amdahl(fr):
    return 1 / sum(p / s for p, s in fr)

paper = amdahl([(0.35, 2.01), (0.45, 1.42), (0.10, 5.39), (0.10, 3.39)])
print(f"paper's own numbers -> S_global = {paper:.4f}  (paper claims 1.85x)")
if "rmsnorm" in RESULTS and "minp" in RESULTS:
    mine = amdahl([(0.35, 2.01), (0.45, 1.42), (0.10, RESULTS["rmsnorm"]), (0.10, RESULTS["minp"])])
    print(f"with MEASURED norm/sampling speedups -> S_global = {mine:.4f}")

# %% [markdown]
# ## Paste back
# Copy everything between the markers.

# %%
print("===== PASTE BACK =====")
for k, val in RESULTS.items():
    print(f"{k:10s} speedup {val:8.2f}x")
print(f"gpu: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
print("===== END =====")
