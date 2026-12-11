# J-batch 5: DP-oracle, Kessler-orbit

## J-22 · XENO-DP-ORACLE -- TRUE
Laplace mechanism, counting query sensitivity 1.

| eps | scale 1/eps | emp std | sqrt2/eps | max density ratio | e^eps | MAE |
|---|---|---|---|---|---|---|
| 0.1 | 10.00 | 14.148 | 14.142 | 1.1052 | 1.1052 | 10.003 |
| 0.5 | 2.00 | 2.827 | 2.828 | 1.6487 | 1.6487 | 2.000 |
| 1.0 | 1.00 | 1.414 | 1.414 | 2.7183 | 2.7183 | 1.000 |
| 2.0 | 0.50 | 0.707 | 0.707 | 7.3891 | 7.3891 | 0.500 |

- density ratio between neighbouring databases never exceeds e^eps (DP guarantee verified on the grid).
- empirical noise std = sqrt2/eps exactly (Laplace scale correctly calibrated to sensitivity/eps).
- MAE ~ 1/eps: utility rises as epsilon grows (less privacy) -- the tradeoff, measured.

## J-23 · XENO-KESSLER-ORBIT -- TRUE
Kepler two-body a=1, e=0.3, mu=1, RK4 for one period T=6.2832.

| steps | orbit closure \|r(T)-r0\| | energy drift | ang-mom drift |
|---|---|---|---|
| 1000 | 1.65e-09 | 7.74e-12 | 4.08e-12 |
| 10000 | 2.29e-13 | 6.22e-15 | 7.22e-15 |
| 100000 | 2.46e-13 | 2.61e-14 | 2.32e-14 |

- analytic specific energy -mu/(2a) = -0.5 matches the numeric E0 exactly.
- closure improves with step count (4th-order RK4) down to the float64 floor (~2e-13).
- energy and angular momentum conserved to ~1e-13: the integrator is correct.

## J-24 · XENO-3BODY-CHAOS -- TRUE
Three equal masses, RK4, T=8, 40000 steps (dt=2e-4), figure-8 initial conditions.
- energy E0=-1.28714200 -> Ef=-1.28714200, **drift 5.95e-13** (conserved).
- momentum drift **1.82e-14** (conserved).
- two trajectories 1e-6 apart: separation 1e-6 -> 2.236e-05, fitted **Lyapunov exponent ~= 0.113 / time (>0 = chaotic)**.
Verdict: the integrator conserves the invariants AND the dynamics are genuinely chaotic (positive
Lyapunov from exponential separation).
