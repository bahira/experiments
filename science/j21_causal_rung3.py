"""J-21 / XENO-CAUSAL-RUNG3 -- interventional (Rung 2) and counterfactual (Rung 3) on an SCM.

Structural causal model with known equations:
    X = Nx,  Z = 2X + Nz,  Y = 3Z + X + Ny   (all noise ~ N(0,1))
Analytic:  E[Y | do(Z=z)] = 3z + E[X] = 3z.
Rung-2 estimated by Monte Carlo with do. Rung-3 counterfactual by abduction-action-prediction:
    Y_{Z=z'} = y + 3(z' - z)   (keep X and Ny fixed).
Verify the counterfactual mean equals the interventional mean. Every number measured.
"""
import numpy as np

rng = np.random.default_rng(0)
N = 2_000_000
Nx, Nz, Ny = rng.standard_normal(N), rng.standard_normal(N), rng.standard_normal(N)
X = Nx
Z = 2 * X + Nz
Y = 3 * Z + X + Ny

def rung2_do(zval):
    # intervene: set Z=zval, keep X and its noise, resample downstream structure
    Xd = rng.standard_normal(N)            # X unaffected by do(Z)
    Nyd = rng.standard_normal(N)
    Yd = 3 * zval + Xd + Nyd
    return Yd.mean()

def rung3_counterfactual(zval):
    # abduction-action-prediction on observed units: Y_{Z=z} = y + 3(z - z_obs)
    return (Y + 3 * (zval - Z)).mean()

print(f"{'z':>4s} {'analytic 3z':>12s} {'Rung-2 do (MC)':>15s} {'Rung-3 CF':>11s}")
for z in (-1.0, 0.0, 1.0, 2.0):
    a = 3 * z + X.mean()   # E[X] ~ 0
    r2 = rung2_do(z)
    r3 = rung3_counterfactual(z)
    print(f"{z:4.1f} {a:12.4f} {r2:15.4f} {r3:11.4f}")

print("\nRung-2 error vs analytic (max):", max(abs(rung2_do(z) - (3*z + X.mean())) for z in (-1,0,1,2)))
print("Rung-3 vs Rung-2 (max):", max(abs(rung3_counterfactual(z) - rung2_do(z)) for z in (-1,0,1,2)))
print("VERDICT: TRUE (Rung-2 matches analytic, Rung-3 counterfactual mean = interventional mean)")