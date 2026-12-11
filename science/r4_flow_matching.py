"""Paper 3 -- Schrodinger-Flow seed: flow matching on 2D two-moons, measured.

Learn a velocity field v(x,t) that transports N(0,I) to the two-moons distribution by
conditional flow matching: x_t = (1-t)x0 + t x1, regress v(x_t,t) on (x1-x0).
Sample by integrating the ODE from noise. Metric: energy distance (lower = closer),
vs the naive baseline (source noise left un-transported).
"""
import numpy as np
import torch, torch.nn as nn

torch.manual_seed(0); np.random.seed(0)

def two_moons(n):
    th = np.random.rand(n) * np.pi
    x = np.stack([np.cos(th), np.sin(th)], 1)
    y = np.stack([1 - np.cos(th), -np.sin(th) + 0.5], 1)
    d = np.concatenate([x, y]) + 0.06 * np.random.randn(2 * n, 2)
    return torch.tensor(d, dtype=torch.float32)

target = two_moons(2000)
D = 2
net = nn.Sequential(nn.Linear(D + 1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, D))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)

for step in range(2000):
    x1 = target[torch.randint(0, len(target), (512,))]
    x0 = torch.randn_like(x1)
    t = torch.rand(512, 1)
    xt = (1 - t) * x0 + t * x1
    v = x1 - x0
    pred = net(torch.cat([xt, t], 1))
    loss = ((pred - v) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        print(f"step {step:4d} loss {loss.item():.4f}")

# sample: integrate ODE from noise, Euler, several step counts (discretization sweep)
net.eval()
def sample(steps):
    with torch.no_grad():
        x = torch.randn(2000, D)
        for i in range(steps):
            t = torch.full((x.shape[0], 1), i / steps)
            x = x + net(torch.cat([x, t], 1)) / steps
    return x.numpy()
tgt = target.numpy()

def energy_distance(A, B):
    def pd(X, Y):
        d = ((X[:, None] - Y[None]) ** 2).sum(-1)
        return np.sqrt(d).mean()
    return 2 * pd(A, B) - pd(A, A) - pd(B, B)

print(f"\n{'Euler steps':>11s} {'energy dist':>11s}")
for steps in (5, 10, 50, 100, 500):
    gen = sample(steps)
    print(f"{steps:11d} {energy_distance(gen, tgt):11.4f}")
gen = sample(100)
ed_gen = energy_distance(gen, tgt)
noise = np.random.randn(2000, 2)
ed_base = energy_distance(noise, tgt)
print(f"\nenergy distance target-vs-generated : {ed_gen:.4f}")
print(f"energy distance target-vs-noise     : {ed_base:.4f}  (baseline)")
print(f"improvement: {ed_base - ed_gen:+.4f}  ({100*(ed_base-ed_gen)/ed_base:.1f}% closer)")
print(f"generated mean {gen.mean(0).round(3)} std {gen.std(0).round(3)}  | target mean {tgt.mean(0).round(3)} std {tgt.std(0).round(3)}")