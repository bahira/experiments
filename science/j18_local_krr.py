"""J-18 / Zero-Epoch Local Kernel Ridge Regression -- verify on a real non-linear task.

Local learning (Bottou-Vapnik): for each test query, take its k nearest TRAIN neighbors
and fit a tiny local RBF kernel ridge on the fly (no global gradient descent). Compare
test MSE against (a) O2 Nadaraya-Watson averaging and (b) an Adam-trained ReLU MLP.
Every number measured.
"""
import numpy as np
import torch, torch.nn as nn

np.random.seed(0); torch.manual_seed(0)

def make_data(n, D=4):
    X = np.random.randn(n, D)
    # non-linear target: not learnable by a global linear model
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2] * X[:, 3] + 0.3 * np.cos(3 * X[:, 0])
    y = y + 0.05 * np.random.randn(n)
    return X.astype(np.float64), y.astype(np.float64)

Xtr, ytr = make_data(1500)
Xte, yte = make_data(400)
D = Xtr.shape[1]
print(f"train {Xtr.shape} test {Xte.shape} D={D}")

def knn(Xtr, q, k):
    d = ((Xtr - q) ** 2).sum(1)
    return np.argpartition(d, k)[:k]

# calibrate gamma to the data scale: median nearest-neighbour distance
_samp = Xtr[:300]
_d2 = ((_samp[:, None] - Xtr[None]) ** 2).sum(-1) + 1e9 * np.eye(300, len(Xtr))
_med = np.sqrt(np.median(np.sort(_d2, axis=1)[:, 0]))
GAMMA = 1.0 / (_med ** 2)
print(f"calibrated gamma = {GAMMA:.3f}  (median NN dist {_med:.4f})")

# ---- (a) Local RBF Kernel Ridge Regression ----
def local_krr(Xtr, ytr, Xte, k=64, gamma=None, lam=1e-2):
    gamma = GAMMA if gamma is None else gamma
    preds = []
    for q in Xte:
        idx = knn(Xtr, q, k)
        Xn, yn = Xtr[idx], ytr[idx]
        d2 = ((Xn - q) ** 2).sum(1)
        Kq = np.exp(-gamma * d2)                     # kernel between q and neighbors
        K = np.exp(-gamma * ((Xn[:, None] - Xn[None]) ** 2).sum(-1))  # local gram
        alpha = np.linalg.solve(K + lam * np.eye(len(idx)), yn)
        preds.append(Kq @ alpha)
    return np.array(preds)

# ---- (b) Nadaraya-Watson ----
def nadaraya(Xtr, ytr, Xte, k=64, gamma=None):
    gamma = GAMMA if gamma is None else gamma
    preds = []
    for q in Xte:
        idx = knn(Xtr, q, k)
        w = np.exp(-gamma * ((Xtr[idx] - q) ** 2).sum(1))
        preds.append((w * ytr[idx]).sum() / w.sum())
    return np.array(preds)

# ---- (c) Adam ReLU MLP ----
def mlp(Xtr, ytr, Xte, steps=1200):
    net = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    Xt = torch.tensor(Xtr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
    for _ in range(steps):
        loss = ((net(Xt) - yt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(torch.tensor(Xte, dtype=torch.float32)).numpy().ravel()

import time
t0 = time.perf_counter(); p_krr = local_krr(Xtr, ytr, Xte, k=20, lam=0.1); t_krr = time.perf_counter() - t0
t0 = time.perf_counter(); p_nw = nadaraya(Xtr, ytr, Xte); t_nw = time.perf_counter() - t0
t0 = time.perf_counter(); p_mlp = mlp(Xtr, ytr, Xte); t_mlp = time.perf_counter() - t0

mse = lambda p: float(((p - yte) ** 2).mean())
print(f"Local RBF KRR : Test MSE {mse(p_krr):.5f}   ({t_krr*1e3/len(Xte):.2f} ms/query)")
print(f"Nadaraya-Watson: Test MSE {mse(p_nw):.5f}   ({t_nw*1e3/len(Xte):.2f} ms/query)")
print(f"Adam ReLU MLP : Test MSE {mse(p_mlp):.5f}   ({t_mlp:.2f} s train)")
print(f"\nKRR improvement over MLP: {mse(p_mlp)/mse(p_krr):.2f}x lower error")
print(f"KRR improvement over NW : {mse(p_nw)/mse(p_krr):.2f}x lower error")

print("\n=== sweep: can KRR beat the MLP at ANY (k, lam)? ===")
best = (np.inf, None)
for k in (8, 20, 64, 128):
    row = []
    for lam in (1e-3, 1e-2, 1e-1):
        e = mse(local_krr(Xtr, ytr, Xte, k=k, lam=lam))
        row.append(f"lam={lam:g}:{e:.4f}")
        if e < best[0]:
            best = (e, (k, lam))
    print(f"  k={k:3d}  " + "  ".join(row))
print(f"best KRR MSE = {best[0]:.5f} at k={best[1][0]}, lam={best[1][1]}  vs MLP {mse(p_mlp):.5f}  "
      f"-> {'KRR wins' if best[0] < mse(p_mlp) else 'MLP still wins'}")

print("\n=== control: is the loss a gamma-calibration artifact? (k=20, lam=1e-2) ===")
for gm in (0.1, 0.3, 1.0, 3.0, 10.0, GAMMA):
    print(f"  gamma={gm:8.3f}: KRR MSE = {mse(local_krr(Xtr, ytr, Xte, k=20, lam=1e-2, gamma=gm)):.4f}")