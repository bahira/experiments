"""R-3 -- Heston stochastic-volatility option pricing (Paper 5 domain result).

Two independent computations of a European call under Heston:
  (a) closed form via the characteristic function (Gil-Pelaez inversion, quadrature)
  (b) Monte Carlo (full-truncation Euler on (S, v))
Self-validations that make the numbers trustworthy:
  - xi -> 0 : the closed form must collapse to Black-Scholes with sigma = sqrt(theta)
  - MC must agree with the closed form within MC standard error
Every number is computed, none assumed.
"""
import numpy as np

S0, K, r, T = 100.0, 100.0, 0.02, 1.0
v0, kappa, theta, xi, rho = 0.04, 1.5, 0.04, 0.3, -0.6   # sqrt(theta)=0.2 -> ~20% vol

def bs_call(S0, K, r, T, sigma):
    from math import log, sqrt, exp
    from statistics import NormalDist
    N = NormalDist().cdf
    d1 = (log(S0/K) + (r + 0.5*sigma*sigma)*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    return S0*N(d1) - K*exp(-r*T)*N(d2)

def heston_cf(u, S0, r, T, v0, kappa, theta, xi, rho):
    iu = 1j*u
    d = np.sqrt((rho*xi*iu - kappa)**2 + xi*xi*(iu + u*u))
    g = (kappa - rho*xi*iu - d) / (kappa - rho*xi*iu + d)
    edt = np.exp(-d*T)
    C = (kappa*theta/xi**2) * ((kappa - rho*xi*iu - d)*T - 2*np.log((1 - g*edt)/(1 - g)))
    D = ((kappa - rho*xi*iu - d)/xi**2) * ((1 - edt)/(1 - g*edt))
    return np.exp(C + D*v0 + iu*np.log(S0) + iu*r*T)

def heston_closed(S0, K, r, T, v0, kappa, theta, xi, rho, U=200.0, n=200000):
    u = np.linspace(1e-8, U, n)
    psi = heston_cf(u, S0, r, T, v0, kappa, theta, xi, rho)
    psi_mi = heston_cf(u - 1j, S0, r, T, v0, kappa, theta, xi, rho)
    psi_neg_i = heston_cf(np.array([-1j]), S0, r, T, v0, kappa, theta, xi, rho)[0]
    e = np.exp(-1j*u*np.log(K))
    P2 = 0.5 + (1/np.pi)*np.trapezoid(np.real(e*psi/(1j*u)), u)
    P1 = 0.5 + (1/np.pi)*np.trapezoid(np.real(e*psi_mi/(1j*u*psi_neg_i)), u)
    return S0*P1 - K*np.exp(-r*T)*P2

def heston_mc(S0, K, r, T, v0, kappa, theta, xi, rho, n=400000, steps=400, seed=1):
    rng = np.random.default_rng(seed)
    dt = T/steps
    S = np.full(n, S0); v = np.full(n, v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n); z2 = rho*z1 + np.sqrt(1-rho*rho)*rng.standard_normal(n)
        vpos = np.maximum(v, 0)
        S *= np.exp((r - 0.5*vpos)*dt + np.sqrt(vpos*dt)*z1)
        v = v + kappa*(theta - vpos)*dt + xi*np.sqrt(vpos*dt)*z2
    payoff = np.maximum(S - K, 0)*np.exp(-r*T)
    return payoff.mean(), payoff.std(ddof=1)/np.sqrt(n)

print("=== validation xi->0 : closed form vs Black-Scholes(sigma=sqrt(theta)) ===")
xi_small = 1e-6
c_lim = heston_closed(S0, K, r, T, v0, kappa, theta, xi_small, rho)
bs = bs_call(S0, K, r, T, np.sqrt(theta))
print(f"heston(xi~0)={c_lim:.6f}  BS(sigma=sqrt(theta))={bs:.6f}  |diff|={abs(c_lim-bs):.2e}")

print("\n=== Heston réel : forme fermée vs Monte Carlo ===")
cf = heston_closed(S0, K, r, T, v0, kappa, theta, xi, rho)
mc, se = heston_mc(S0, K, r, T, v0, kappa, theta, xi, rho)
print(f"closed form = {cf:.6f}")
print(f"Monte Carlo = {mc:.6f} +/- {se:.6f} (1 SE)  |  {(mc-cf)/se:+.2f} SE d'écart")
print(f"BS(sigma=sqrt(theta)) = {bs:.6f}  (pour situer, pas le même modèle)")
print("\nVERDICT:", "consistent (<3 SE)" if abs(mc-cf) < 3*se else "INCONSISTENT")
print(f"vol stochastique (xi={xi}, rho={rho}) change le prix de {cf-bs:+.4f} vs BS vol plate")

print("\n=== audit : biais de discrétisation vs bruit Monte Carlo ===")
for steps in (50, 100, 400, 1600):
    mc_s, se_s = heston_mc(S0, K, r, T, v0, kappa, theta, xi, rho, n=400000, steps=steps, seed=7)
    print(f"steps={steps:5d}: MC={mc_s:.6f} +/- {se_s:.6f}  ({(mc_s-cf)/se_s:+.2f} SE vs forme fermée)")