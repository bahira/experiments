# %% [markdown]
# # J-19 on a Tesla T4 -- MPPI CartPole swing-up, multi-seed
# Source: *XENO-MPPI*. The CPU run left one open question: the steady-state reward was
# **non-monotone** in the number of rollouts K (0.991 / 0.706 / 0.997 for K=100/400/800) --
# single seed each. A GPU vectorizes the rollouts, so we can run **many seeds** and settle it:
# does more compute reliably help, or is it variance?
#
# Runtime: GPU (Runtime > Change runtime type > T4 GPU). Send back the final block.

# %%
import torch
assert torch.cuda.is_available(), "no GPU: set Runtime > Change runtime type > T4 GPU"
dev = torch.device("cuda")
torch.manual_seed(0)
print("gpu:", torch.cuda.get_device_name(0), " torch:", torch.__version__)

g, mc, mp, l, fm, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
TM = mc + mp
dtype = torch.float64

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

# %% [markdown]
# ## Single run first (K=400), then the multi-seed sweep

# %%
r = run_mppi()
ss = sum(r[2 * len(r) // 3:]) / (len(r) - 2 * len(r) // 3)
print(f"single run K=400: steady-state reward = {ss:+.3f}")

# %%
import statistics as st
print(f"{'K':>5s}  {'steady reward mean +- std':>26s}  seeds")
for K in (100, 400, 1000):
    vals = []
    for seed in range(10):
        r = run_mppi(K=K, seed=seed)
        vals.append(sum(r[2 * len(r) // 3:]) / (len(r) - 2 * len(r) // 3))
    print(f"{K:5d}  {st.mean(vals):+.3f} +- {st.stdev(vals):.3f}   {[round(v,2) for v in vals]}")

# %% [markdown]
# ## Paste back
# Copy everything between the markers.

# %%
print("===== PASTE BACK =====")
print(f"gpu: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
print("===== END =====")
