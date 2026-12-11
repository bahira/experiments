"""J-39 / XENO-SYNAPSE-LORA -- adapter synthesis from noisy probes: retrieval vs SGD.

A 4x16 adapter is a 64D vector; 8 probes x 4 outputs give 32 observable responses.
Index N adapter vectors by their 32D responses, retrieve the isometric (cosine,
beta=40) expectation for a new noisy observation, and compare with 80-step SGD on
the SAME 8 shots by test MSE on 64 unseen 16D inputs. A ridge reference is printed
to show where the retrieval sits relative to the analytic optimum.

Two indexed families, because the paper's claim depends on the manifold prior:
  intrinsic 64 (full-rank Gaussian on the sphere) and intrinsic 8 (an 8D manifold).
Scope: N = 2^16 here (the paper indexes 2^20) and wall-clock ms are CPU numpy, not
comparable to the paper's C build -- the MSE comparison is what is tested.
"""
import time
import numpy as np

dW, dIn, dOut, nprobe = 64, 16, 4, 8
N = 1 << 16
sigma, beta = 0.25, 40.0


def run(intrinsic, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((nprobe * dOut, dW))       # probe operator (32 x 64)
    A = rng.standard_normal((dW, intrinsic))

    Z = rng.standard_normal((N, intrinsic))
    V = Z @ A.T
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    K = V @ P.T
    Kn = K / np.linalg.norm(K, axis=1, keepdims=True)

    z_true = rng.standard_normal(intrinsic)
    V_true = A @ z_true
    V_true /= np.linalg.norm(V_true)
    k_obs = P @ V_true + sigma * rng.standard_normal(P.shape[0])
    kn_obs = k_obs / np.linalg.norm(k_obs)

    t0 = time.perf_counter()
    cos = Kn @ kn_obs
    w = np.exp(beta * (cos - cos.max()))
    V_ret = (w @ V) / w.sum()
    t_ret = time.perf_counter() - t0

    def sgd(lr, steps=80):
        W = np.zeros(dW)
        for _ in range(steps):
            W -= lr * 2 * P.T @ (P @ W - k_obs) / P.shape[0]
        return W

    best = None
    for lr in (1e-3, 1e-2, 5e-2, 1e-1, 2e-1):
        W = sgd(lr)
        e = np.mean((P @ W - k_obs) ** 2)
        if best is None or e < best[0]:
            best = (e, lr, W)
    _, lr_best, V_sgd = best

    lam = 1e-2
    V_ridge = P.T @ np.linalg.solve(P @ P.T + lam * np.eye(P.shape[0]), k_obs)

    X = rng.standard_normal((64, dIn))

    def test_mse(Vw):
        return np.mean((X @ Vw.reshape(dOut, dIn).T - X @ V_true.reshape(dOut, dIn).T) ** 2)

    print(f"intrinsic dim {intrinsic:2d} (N={N}, probes 32/{dW} observed, sigma={sigma}, beta={beta}, "
          f"retrieval {t_ret*1e3:.2f} ms CPU):")
    print(f"    SGD 80 steps (lr={lr_best}): test MSE {test_mse(V_sgd):.4f}   "
          f"ridge: {test_mse(V_ridge):.4f}   isometric retrieval: {test_mse(V_ret):.4f}   "
          f"-> retrieval {'BEATS' if test_mse(V_ret) < test_mse(V_sgd) else 'LOSES TO'} SGD "
          f"({test_mse(V_sgd)/test_mse(V_ret):.1f}x)")
    return test_mse(V_sgd), test_mse(V_ret)


for intrinsic in (64, 8):
    sg, rt = zip(*[run(intrinsic, seed) for seed in range(5)])
    print(f"  MEAN over 5 seeds, intrinsic {intrinsic:2d}: SGD {np.mean(sg):.4f} +- {np.std(sg):.4f}   "
          f"retrieval {np.mean(rt):.4f} +- {np.std(rt):.4f}   "
          f"-> {np.mean(sg)/np.mean(rt):.1f}x")
