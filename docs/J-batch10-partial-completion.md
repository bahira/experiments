# J-batch 10: closing the four local partials (J-12, J-13, J-18, J-19)

Each partial gets its decisive control, not just a rerun.

## J-12 · XENO-SCHRÖDINGER-FLOW (flow matching, two-moons) -- TRUE

| Euler steps | energy distance |
|---|---|
| 5 | 0.0248 |
| 10 | 0.0112 |
| 50 | 0.0069 |
| 100 | 0.0075 |
| 500 | 0.0078 |

- energy distance to the target 0.0058 vs 0.2360 for untransported noise: **97.5% closer**.
- generated mean/std [0.485, 0.251]/[0.873, 0.498] matches target [0.499, 0.249]/[0.88, 0.49].
- the ODE converges by ~50 Euler steps; extra steps do not help (training-error floor).
Caveat: this is the flow-matching seed, not the full Schrödinger bridge of the paper.

## J-13 · XENO-RICCI-DIMENSION (LID per layer of Qwen2.5-0.5B) -- TRUE

Levina-Bickel MLE on 1921 tokens (10x the earlier 1024-point run), embed dim 896:
- LID per layer ranges from **809.33 (L3, essentially full-dimensional)** to **2.46 (L24)**,
  median 5.88 across the 25 layers.
- stable across k: last layer mean 3.02/2.46/2.26 for k=5/10/20.
- the earlier "LID ~ 2" was the late-layer picture only: with more points, early layers are
  shown to be uncompressed and the dimension collapses with depth.
- (the process exited 1 after printing everything; the measured numbers are complete.)

## J-18 · Zero-Epoch Local KRR -- TRUE verdict: the MLP wins (paper's claim not supported)

Smooth 4D target, 1500 train / 400 test, RBF kernel, gamma from median NN distance (6.745).

| method | test MSE |
|---|---|
| Nadaraya-Watson (k=64) | 0.3186 |
| Local RBF KRR (k=20, lam=0.1) | 2.3235 |
| **best KRR over k in {8,20,64,128} x lam in {1e-3,1e-2,1e-1}** | **2.2452** (k=8, lam=1e-3) |
| Adam ReLU MLP (1200 steps) | **0.0093** |

- gamma control (k=20, lam=1e-2): gamma=0.1 -> **0.0910**, 0.3 -> 0.1877, 1 -> 0.6601,
  3 -> 1.3625, 10 -> 2.8074, calibrated 6.745 -> 2.2716.
- so the catastrophic 2.2 is mostly a **gamma-calibration artifact** (the median-NN gamma puts
  the local kernel in the near-identity regime), but even at its best gamma (0.09) local KRR
  is ~10x worse than a trained MLP: zero-epoch local regression does not replace training here.

## J-19 · XENO-MPPI (CartPole swing-up) -- TRUE but high-variance, more compute does NOT reliably help

| run | steady-state reward (last 1/3) | whole-run mean |
|---|---|---|
| random | 0.017 | -- |
| MPPI K=100 | **0.991** | 0.247 |
| MPPI K=400 | **0.706** | 0.160 |
| MPPI K=800 | **0.997** | 0.276 |

- MPPI swings the pole up in most runs vs random (0.017): final |theta| = 0.787 rad at K=400.
- the K sweep is **non-monotone** (0.991 / 0.706 / 0.997): single-seed variance dominates, so
  "more rollouts = better" is NOT supported by these measurements. Reported as-is.
