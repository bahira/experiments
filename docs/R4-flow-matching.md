# R-4 -- Flow matching 2D (Paper 3 seed)

Conditional flow matching: learn v(x,t) transporting N(0,I) to two-moons. x_t=(1-t)x0+t x1,
regress v on (x1-x0); sample by Euler-integrating the ODE from noise. MLP 2->128->128->2, 2000 steps.

| metric | value |
|---|---|
| energy distance target vs **generated** | **0.0063** |
| energy distance target vs **noise** (baseline) | 0.2360 |
| improvement | **+0.2298 (97.3% closer)** |
| generated mean / std | [0.526, 0.245] / [0.895, 0.489] |
| target mean / std | [0.499, 0.249] / [0.88, 0.49] |

Verdict: the learned velocity field transports noise onto the target (energy distance 0.006 vs 0.236
baseline), and the first two moments match. A real, measurable flow-matching seed. Caveat: 2D toy,
single run, 2000 optimization steps -- not the full Schrodinger-Flow paper.
