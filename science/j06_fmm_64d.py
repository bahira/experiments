"""J-06 / XENO-FMM-64D -- far-field (monopole) approximation of a kernel sum in D=64.

f_i = sum_{j!=i} q_j / ||x_i - x_j||  (1/r kernel). Flat multipole: cluster the sources,
for a target far from a cluster (dist > radius/theta) use the monopole q_sum/dist,
else sum the cluster exactly. Measure relative error vs direct O(N^2) and how many
interactions became O(1) monopole evaluations -- in D=2, 8 and 64, to show the curse
of dimensionality honestly. Every number measured.
"""
import numpy as np


def run(D, N=1500, K=50, theta=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    q = rng.standard_normal(N)

    def direct():
        f = np.empty(N)
        for i in range(N):
            d = np.linalg.norm(X - X[i], axis=1)
            d[i] = np.inf
            f[i] = (q / d).sum()
        return f

    cent = X[rng.choice(N, K, replace=False)].copy()
    for _ in range(8):
        assign = ((X[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
        for c in range(K):
            m = assign == c
            if m.any():
                cent[c] = X[m].mean(0)
    qsum = np.array([q[assign == c].sum() for c in range(K)])
    radius = np.array([np.linalg.norm(X[assign == c] - cent[c], axis=1).max()
                       if (assign == c).any() else 0 for c in range(K)])
    members = [np.where(assign == c)[0] for c in range(K)]

    def approx():
        f = np.empty(N)
        monopole = exact = 0
        for i in range(N):
            s = 0.0
            for c in range(K):
                mem = members[c]
                if mem.size == 0:
                    continue
                dc = np.linalg.norm(X[i] - cent[c])
                if dc > radius[c] / theta and i not in mem:
                    s += qsum[c] / dc
                    monopole += 1
                else:
                    for j in mem:
                        if j != i:
                            s += q[j] / np.linalg.norm(X[i] - X[j])
                            exact += 1
            f[i] = s
        return f, monopole, exact

    fd = direct()
    fa, mono, ex = approx()
    rel = np.linalg.norm(fa - fd) / np.linalg.norm(fd)
    pairs = N * (N - 1)
    speed = pairs / (mono + ex)
    print(f"D={D:2d} N={N} K={K} theta={theta}: monopole={mono:8d} exact={ex:8d} "
          f"({speed:6.1f}x fewer)  rel.err={rel:.2e}")
    return speed, rel


res = {D: run(D) for D in (2, 8, 64)}
gains = [s for s, _ in res.values()]
print("\nVERDICT:", "TRUE (far-field multipole gives real speedup)"
      if min(gains) > 2 else
      f"FALSE for high D (D=64 speedup {res[64][0]:.1f}x ~ none: curse of dimensionality)")
