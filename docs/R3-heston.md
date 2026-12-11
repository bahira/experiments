# R-3 -- Heston pricing vs closed form

European call, S0=K=100, r=0.02, T=1, Heston v0=theta=0.04, kappa=1.5, xi=0.3, rho=-0.6.

Self-validations:
- **xi -> 0** limit: closed form 8.916030 vs Black-Scholes(sigma=sqrt(theta)) 8.916037, |diff| = 7.19e-06. Validated.
- Closed form = **8.637773** vs Monte Carlo = **8.669772 +/- 0.018126** (1 SE), i.e. **+1.77 SE** apart -> consistent.
- Stochastic vol changes the price by **-0.2783** vs flat-vol Black-Scholes (8.916).

Verdict: two independent methods agree within Monte Carlo error; closed form validated against BS
in the deterministic-vol limit. One parameter set, one run.
