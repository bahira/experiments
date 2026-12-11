"""J-34 / XENO-AML-GRAPH -- spectral heat-kernel signatures for ring detection.

Each graph -> normalized-Laplacian eigenvalues -> heat trace at 64 log-spaced scales
(NetLSD) -> 64-D signature. Index M signatures, answer a Gaussian-KDE density query
(ln Z, N_eff = exp(entropy of the weights)) and an exact NN query, all by brute force.
Injected cyclic rings must stand out from hub-like background graphs. Every number
measured. Scope: M=4000 graphs of 40 nodes (paper: 2^20 signatures of 64-D).
tau range [1e-2, 1e2] and per-dim z-scoring are INFERRED (the paper does not state them).
"""
import numpy as np

rng = np.random.default_rng(0)
n, M, N_RING = 40, 4000, 8
taus = np.logspace(-2, 2, 64)


def heat_sig(A):
    d = A.sum(1)
    d = np.where(d == 0, 1, d)
    L = np.eye(n) - (A / np.sqrt(d[:, None])) / np.sqrt(d[None, :])
    lam = np.linalg.eigvalsh(L)
    K = np.exp(-np.outer(taus, lam)).sum(1)
    return K / n


def hub_graph():
    A = np.triu((rng.random((n, n)) < 0.06).astype(float), 1)
    A = A + A.T
    for _ in range(3):                       # planted hubs
        h = rng.integers(0, n)
        tgt = rng.choice(n, 12, replace=False)
        A[h, tgt] = 1
        A[tgt, h] = 1
    return A


def ring_graph():
    A = np.triu((rng.random((n, n)) < 0.02).astype(float), 1)
    A = A + A.T
    L = rng.integers(5, 9)                    # C5..C8
    cyc = rng.choice(n, L, replace=False)
    for i in range(L):
        a, b = cyc[i], cyc[(i + 1) % L]
        A[a, b] = A[b, a] = 1
    for _ in range(20):                       # camouflage pendant edges
        a, b = rng.choice(n, 2, replace=False)
        A[a, b] = A[b, a] = 1
    return A


graphs = [hub_graph() for _ in range(M - N_RING)] + [ring_graph() for _ in range(N_RING)]
X = np.array([heat_sig(A) for A in graphs])
bg = X[:M - N_RING]
X = (X - bg.mean(0)) / bg.std(0)               # z-score against the background
labels = np.array([0] * (M - N_RING) + [1] * N_RING)

print(f"M={M} graphs, {n} nodes, {N_RING} injected rings, signature dim {X.shape[1]}")
print(f"{'sigma':>6s} {'Neff hub':>10s} {'Neff ring':>11s} {'ratio':>8s} {'top8 prec':>10s} {'top8 rec':>9s} {'ring-bg':>8s} {'bg-bg':>7s}")

def kde_query(q, X, sigma, exclude=None):
    d2 = ((X - q) ** 2).sum(1)
    if exclude is not None:
        d2[exclude] = np.inf
    w = np.exp(-d2 / (2 * sigma * sigma))
    p = w / w.sum()
    S = -(p[p > 0] * np.log(p[p > 0])).sum()
    return np.log(w.mean()), np.exp(S), d2

q_hub = X[0]
for sigma in (0.05, 0.10, 0.25, 0.50, 1.0):
    lz_h, ne_h, _ = kde_query(q_hub, X, sigma, exclude=0)
    # ring query: average over the injected rings, leave-one-out each time
    ne_r, prec, rec, d_rb = [], [], [], []
    for i in range(M - N_RING, M):
        _, ne, d2 = kde_query(X[i], X, sigma, exclude=i)
        ne_r.append(ne)
        top8 = np.argsort(d2)[:8]
        hits = labels[top8].sum()
        prec.append(hits / 8); rec.append(hits / (N_RING - 1))
        d_rb.append(np.sqrt(((X - X[i]) ** 2).sum(1)[labels == 0].min()))
    rr = np.random.default_rng(1).choice(M - N_RING, 50, replace=False)
    d_bb = []
    for r in rr:
        dd = ((X - X[r]) ** 2).sum(1)
        dd[r] = np.inf
        d_bb.append(np.sqrt(dd[labels == 0].min()))
    print(f"{sigma:6.2f} {ne_h:10.1f} {np.mean(ne_r):11.1f} {ne_h/np.mean(ne_r):8.1f} "
          f"{np.mean(prec):10.2f} {np.mean(rec):9.2f} {np.mean(d_rb):8.2f} {np.mean(d_bb):7.2f}")

print("\n(paper claims: hub N_eff=627883 vs ring N_eff=10, i.e. ratio ~6e4, at sigma=0.10)")
