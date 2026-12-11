# %% [markdown]
# # T4 GPU notebook -- all remaining GPU measurements in one run (v2)
# Two pending measurements of the papersclean corpus, merged:
#
# **Part A -- J-37 numerical invariants / GPU latency table**
# (paper: *Invariants numériques, réduction de VRAM et compilateurs auto-falsifiants*).
# Each section measures a speedup **and** its numerical invariant (L_inf residual).
# v2 fixes A1: the v1 parallel-scan formula overflowed (L_inf = nan). It now uses a
# numerically bounded block scan, and the invariant is measured on a contractive
# recurrence (a in [0.5, 0.99]) where both sides stay finite.
#
# **Part B -- J-19 MPPI CartPole swing-up, multi-seed**
# (paper: *XENO-MPPI*). Settles the open question: is the steady-state reward really
# non-monotone in the number of rollouts K, or is it single-seed variance?
#
# Runtime: **GPU** (Runtime > Change runtime type > T4 GPU), then Run all.
# At the end, copy the block between the `===== PASTE BACK =====` markers and send it.

# %%
import subprocess, torch
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip())
print("torch", torch.__version__)
assert torch.cuda.is_available(), "no GPU: set Runtime > Change runtime type > T4 GPU"
dev = torch.device("cuda")
RESULTS = {}   # name -> (speedup, L_inf)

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

def record(name, speedup, linf):
    RESULTS[name] = (speedup, linf)
    print(f"{name:8s} speedup {speedup:9.2f}x   L_inf {linf:.2e}")

# %% [markdown]
# ## A1. Parallel scan (SSM / Mamba) vs sequential recurrence
# Paper: 37.578 ms -> 0.0830 ms (452.61x), L_inf = 2.24e-5.
#
# The naive log-space scan `exp(cumsum(log a)) * cumsum(u * exp(-cumsum(log a)))`
# **overflows**: `cumsum(log a)` grows like -T*0.045, so `exp(-la)` hits inf. v2 uses
# a block scan (block of 64): inside a block `lc` is bounded by 64*log 2 ~ 44, then a
# carried state propagates block to block (1024 scalar steps instead of 65536).
# `a` is drawn in [0.5, 0.99] for the invariant so the recurrence is contractive and
# both implementations stay finite (with a in [0.5, 1.5) the sequence itself can
# overflow, so no L_inf would be meaningful).

# %%
T = 1 << 16
a = torch.rand(T, device=dev) * 0.49 + 0.5
u = torch.randn(T, device=dev)

def seq_scan():
    h = torch.zeros((), device=dev)
    out = torch.empty(T, device=dev)
    for t in range(T):
        h = a[t] * h + u[t]
        out[t] = h
    return out

def par_scan(BLK=64):
    n = T // BLK
    aa, uu = a.view(n, BLK), u.view(n, BLK)
    lc = torch.cumsum(torch.log(aa), 1)                  # bounded: |lc| <= BLK * log 2
    S = torch.exp(lc) * torch.cumsum(uu * torch.exp(-lc), 1)
    Pend = torch.exp(lc[:, -1])
    h0 = torch.empty(n, device=dev)
    carry = torch.zeros((), device=dev)
    for k in range(n):                                  # 1024 scalar steps
        h0[k] = carry
        carry = Pend[k] * carry + S[k, -1]
    return (S + torch.exp(lc) * h0[:, None]).reshape(T)

h1, h2 = seq_scan(), par_scan()
res_scan = ((h1 - h2).abs().max() / h1.abs().max()).item()
t_seq, t_par = bench(seq_scan, iters=3, warmup=1), bench(par_scan)
record("scan", t_seq / t_par, res_scan)

# %% [markdown]
# ## A2. Min-P sampling: sort-free mask vs torch.sort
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

linf = 0.0 if bool((mask_sorted() == mask_free()).all()) else 1.0
t_s, t_f = bench(mask_sorted), bench(mask_free)
record("minp", t_s / t_f, linf)

# %% [markdown]
# ## A3. Tree attention (speculative decoding) vs per-branch passes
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
record("tree", t_naive / t_tree, res_tree)

# %% [markdown]
# ## A4. Triton fused Residual + RMSNorm vs eager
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
    record("rmsnorm", t_e / t_t, res_norm)
except ImportError as exc:
    print("triton not available:", exc)

# %% [markdown]
# ## A5. Amdahl decomposition with the measured numbers
# Paper: 1.85x global from 35% attention (2.01x), 45% MLP (1.42x), 10% norm (5.39x), 10% sampling (3.39x).

# %%
def amdahl(fr):
    return 1 / sum(p / s for p, s in fr)

paper = amdahl([(0.35, 2.01), (0.45, 1.42), (0.10, 5.39), (0.10, 3.39)])
print(f"paper's own numbers -> S_global = {paper:.4f}  (paper claims 1.85x)")
if "rmsnorm" in RESULTS and "minp" in RESULTS:
    mine = amdahl([(0.35, 2.01), (0.45, 1.42),
                   (0.10, RESULTS["rmsnorm"][0]), (0.10, RESULTS["minp"][0])])
    RESULTS["amdahl"] = (mine, 0.0)
    print(f"with MEASURED norm/sampling speedups -> S_global = {mine:.4f}")

# %% [markdown]
# # Part B -- J-19 MPPI CartPole swing-up, multi-seed
# The CPU run left one open question: the steady-state reward was **non-monotone** in K
# (0.991 / 0.706 / 0.997 for K=100/400/800), single seed each. A GPU vectorizes the
# rollouts, so we run **10 seeds per K** and settle it: does more compute reliably help?

# %%
g, mc, mp, l, fm, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
TM = mc + mp
dtype = torch.float64
torch.manual_seed(0)

def step(s, u):
    x, xd, th, thd = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    u = torch.clamp(u, -fm, fm)
    temp = (u + mp * l * thd * thd * torch.sin(th)) / TM
    thacc = (g * torch.sin(th) - torch.cos(th) * temp) / (l * (4 / 3 - mp * torch.cos(th) ** 2 / TM))
    xacc = temp - mp * l * thacc * torch.cos(th) / TM
    return torch.stack([x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc], 1)

def rollout_cost(state, U, noise):
    K, H = noise.shape
    s = state.repeat(K, 1)
    cost = torch.zeros(K, device=dev, dtype=dtype)
    for t in range(H):
        u = U[t] + noise[:, t]
        s = step(s, u)
        th, thd = s[:, 2], s[:, 3]
        Ed = 0.5 * thd * thd - (g / l) * torch.cos(th)
        cost += (Ed + g / l) ** 2 + 0.01 * s[:, 0] ** 2 + 0.001 * u ** 2
    return cost

def run_mppi(episodes=200, H=100, K=400, lam=0.5, sigma=1.0, seed=0):
    gen = torch.Generator(device=dev).manual_seed(seed)
    s0 = torch.tensor([0.0, 0.0, torch.pi + 0.1, 0.0], device=dev, dtype=dtype)
    state = s0.clone()
    U = torch.zeros(H, device=dev, dtype=dtype)
    rewards = []
    for _ in range(episodes):
        noise = torch.randn(K, H, generator=gen, device=dev, dtype=dtype) * sigma
        costs = rollout_cost(state, U, noise)
        w = torch.exp(-(costs - costs.min()) / lam); w /= w.sum()
        U = (w[:, None] * (U[None, :] + noise)).sum(0)
        state = step(state[None, :], U[:1])[0]
        U = torch.cat([U[1:], U[-1:]])
        rewards.append(torch.cos(state[2]).item())
        if abs(state[0]) > 3 or abs(state[3]) > 30:
            state = s0.clone(); U = torch.zeros(H, device=dev, dtype=dtype)
    return rewards

# %%
def steady(r):
    return sum(r[2 * len(r) // 3:]) / (len(r) - 2 * len(r) // 3)

r = run_mppi()
print(f"single run K=400: steady-state reward = {steady(r):+.3f}")

# %%
import statistics as st
SWEEP = {}
for K in (100, 400, 1000):
    vals = [steady(run_mppi(K=K, seed=seed)) for seed in range(10)]
    SWEEP[K] = vals
    print(f"{K:5d}  {st.mean(vals):+.3f} +- {st.stdev(vals):.3f}   {[round(v, 2) for v in vals]}")

# %% [markdown]
# # Paste back
# Copy everything between the markers.

# %%
print("===== PASTE BACK =====")
print(f"gpu: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
for k, (sp, li) in RESULTS.items():
    print(f"A/{k:8s} speedup {sp:9.2f}x   L_inf {li:.2e}")
for K, vals in SWEEP.items():
    print(f"B/K={K:<5d} steady reward {st.mean(vals):+.3f} +- {st.stdev(vals):.3f}  {[round(v, 2) for v in vals]}")
print("===== END =====")
