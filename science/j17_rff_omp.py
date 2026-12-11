"""J-17 / Compact Random-Fourier Neural Network via greedy OMP grafting.

Random kitchen sinks approximate a shift-invariant kernel with random cosine features
phi_j(x)=cos(w_j.x+b_j). Instead of hundreds of random features, greedily SELECT a few
neurons from a large candidate pool by Orthogonal Matching Pursuit, then exact ridge.
Baseline: same number of RANDOM neurons. Every number measured.
"""
import numpy as np

rng = np.random.default_rng(0)
D, Dact = 8, 4
Ntr, Nte, C, STEPS = 600, 256, 20000, 12

def f(X):
    return np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2] * X[:, 3] + 0.3 * np.cos(3 * X[:, 0])

Xtr = rng.standard_normal((Ntr, D)); ytr = f(Xtr)
Xte = rng.standard_normal((Nte, D)); yte = f(Xte)

# candidate cosine neurons
W = rng.standard_normal((C, D)); b = rng.uniform(0, 2 * np.pi, C)

def features(X):
    return np.cos(X @ W.T + b)          # [n, C]

Ptr, Pte = features(Xtr), features(Xte)

def ridge(P, y, lam=1e-3):
    A = P.T @ P + lam * np.eye(P.shape[1])
    return np.linalg.solve(A, P.T @ y)

# greedy OMP
selected = []
resid = ytr.copy()
for step in range(STEPS):
    corr = Ptr.T @ resid
    corr[selected] = 0
    j = int(np.argmax(np.abs(corr)))
    selected.append(j)
    w = ridge(Ptr[:, selected], ytr)
    resid = ytr - Ptr[:, selected] @ w

w_omp = ridge(Ptr[:, selected], ytr)
tr_omp = float(((Ptr[:, selected] @ w_omp - ytr) ** 2).mean())
te_omp = float(((Pte[:, selected] @ w_omp - yte) ** 2).mean())

# baseline: same count, random neurons
rnd = rng.choice(C, STEPS, replace=False)
w_rnd = ridge(Ptr[:, rnd], ytr)
tr_rnd = float(((Ptr[:, rnd] @ w_rnd - ytr) ** 2).mean())
te_rnd = float(((Pte[:, rnd] @ w_rnd - yte) ** 2).mean())

print(f"candidates {C}, selected {STEPS} neurons, D={D} (4 active)")
print(f"OMP-grafted : Train MSE {tr_omp:.5f}  Test MSE {te_omp:.5f}")
print(f"random-{STEPS}  : Train MSE {tr_rnd:.5f}  Test MSE {te_rnd:.5f}")
print(f"\ngeneralization gain: {te_rnd/te_omp:.2f}x lower test error from selection vs random")