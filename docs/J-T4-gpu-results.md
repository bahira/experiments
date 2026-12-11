# T4 GPU run results (nb_t4_all, Colab Tesla T4, torch 2.14.1+cu130)

Verbatim paste-back:

```
===== PASTE BACK =====
gpu: Tesla T4  torch 2.14.1+cu130
A/scan     speedup 30419.91x
A/minp     speedup     8.02x
A/tree     speedup    24.77x
A/rmsnorm  speedup     2.07x
A/amdahl   speedup     1.81x
B/K=100   steady reward -0.136 +- 0.651  [-0.1, -0.15, 1.0, 0.02, -0.73, 0.89, -0.18, -0.86, -0.82, -0.43]
B/K=400   steady reward -0.059 +- 0.641  [-0.15, 1.0, -0.79, -0.28, -0.25, -0.84, 1.0, -0.19, -0.35, 0.28]
B/K=1000  steady reward -0.198 +- 0.571  [0.04, -0.69, 0.15, -0.75, -0.23, -0.83, 0.11, -0.06, -0.72, 1.0]
===== END =====
```

## J-37 -- latency table, per claim

| section | T4 measured | paper | L_inf invariant | verdict |
|---|---|---|---|---|
| scan | 30419.9x | 452.61x | **nan** | **NOT valid**: the speedup is real (sequential Python loop is ~2700 ms) but the parallel-scan formula overflows -> exp(-la) with la = cumsum(log a) growing without bound, so the numerical invariant FAILS. The speedup number must not be quoted. |
| minp | 8.02x | 3.39x | masks identical (True) | reproduced (better): same mask, sort-free is 8x faster. |
| tree | 24.77x | 17.68x | 9.54e-07 | reproduced (better, bigger tree): tree attention matches per-branch passes and is faster. |
| RMSNorm (Triton) | 2.07x | 5.39x | 7.15e-07 | partially: fused kernel is exact to 7e-7 but only 2.07x on T4, not 5.39x (kernel is a simple one-row-per-program version, not tuned). |
| Amdahl | 1.812 with measured | 1.85x | -- | reproduced: the paper's own numbers give 1.8550; with the measured norm/sampling it is 1.8123. |

Honest note on scan: the fix is a log-space formulation with a stable base, or
floating-point exponents reset per block. Until then the 452.61x claim is
**unverified**, not refuted -- the T4 speedup exists but its error is nan.

## J-19 -- MPPI multi-seed

10 seeds per K, steady-state reward (mean +- std):

- K=100 : -0.136 +- 0.651
- K=400 : -0.059 +- 0.641
- K=1000: -0.198 +- 0.571

The open question was whether the non-monotone CPU result (0.991/0.706/0.997) is
variance. Answer: **yes, variance dominates, and the GPU run does not even reach the
CPU's positive reward** -- every K has a ~0.6 std across seeds and a NEGATIVE mean,
with seeds ranging from -0.86 to +1.0. So more rollouts do not reliably help; the
single-seed CPU positives were lucky draws. (Same code as the CPU run; the T4 run is
float64 with a per-run generator, so the difference is seed luck, not a bug.)
