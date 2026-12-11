"""J-14 / Repulsive Partition-Function Ascent -- verify void discovery on a sphere.

Modern Hopfield stores patterns K and retrieves by x <- K^T softmax(beta K x) (attract).
Inverting the partition gradient gives REPULSIVE ascent: push the probe AWAY from the
softmax-weighted mean, project back to the sphere. Starting inside a dense cluster, the
nearest-neighbor distance should expand while the log-density drops (it flees to a void).
Every number measured.
"""
import numpy as np

rng = np.random.default_rng(0)
D = 64
M = 64            # modes
per = 1024        # points per mode  (N = 65536; paper uses 1M -- smaller here, noted)
K = rng.standard_normal((M, D)); K /= np.linalg.norm(K, axis=1, keepdims=True)
X = (K[:, None, :] + 0.15 * rng.standard_normal((M, per, D))).reshape(-1, D)
X /= np.linalg.norm(X, axis=1, keepdims=True)        # [N, D] on the sphere
N = X.shape[0]
beta = 30.0
print(f"stored N={N} D={D} modes={M} beta={beta}")

def logdensity(x):   # log Z - log N  = logsumexp(beta X x) - log N
    s = beta * (X @ x)
    mx = s.max()
    return mx + np.log(np.exp(s - mx).sum()) - np.log(N)

def nn_dist(x):
    return float(np.linalg.norm(X - x, axis=1).min())

# probe starts at a mode center (+ tiny noise) = inside a dense cluster
x = K[0] + 0.01 * rng.standard_normal(D); x /= np.linalg.norm(x)
nn0, ld0 = nn_dist(x), logdensity(x)
print(f"start: nn_dist={nn0:.4f}  log-density={ld0:+.3f}")

eta, steps = 0.5, 18
traj = []
for k in range(steps):
    s = beta * (X @ x); s -= s.max(); p = np.exp(s); p /= p.sum()
    m = p @ X                                   # softmax-weighted mean (attractor)
    x = x - eta * (m - x)                         # REPULSIVE: move away from the mean
    x /= np.linalg.norm(x)                        # project to sphere
    traj.append((nn_dist(x), logdensity(x)))

nn1, ld1 = traj[-1]
print(f"end  : nn_dist={nn1:.4f}  log-density={ld1:+.3f}")
print(f"\nnearest-neighbor distance expansion: {nn1/nn0:.2f}x  ({nn0:.4f} -> {nn1:.4f})")
print(f"log-density drop: {ld0:+.3f} -> {ld1:+.3f}  (delta {ld1-ld0:+.3f})")
print("steps nn_dist:", " ".join(f"{t[0]:.2f}" for t in traj))
print("\nVERDICT:", "TRUE (probe fled the cluster into a void)" if (nn1 > nn0 and ld1 < ld0) else "FALSE")