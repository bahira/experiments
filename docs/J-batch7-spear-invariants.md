# J-batch 7: GROUNDED-SPEAR (J-38), INVARIANTS-NUMERIQUES-VRAM (J-37)

Both papers mix exact math with GPU/hardware latency claims. This machine (CPU only)
can verify the exact-math invariants; the latency tables cannot be reproduced here.

## J-38 · GROUNDED-SPEAR-V1200 -- TRUE for the exactness theorems, MIXED for the controller

| claim | measured | verdict |
|---|---|---|
| E8 roots: 240 vectors, all norm^2=2 | 240, True | TRUE |
| Th.8 4-design: sum r r^T = 60 I8 | max deviation **0.00e+00** | TRUE (exact) |
| BT31 E8 fast decoder vs brute force ([-2,2]^8 lattice) | 3/3 queries identical distances, point in E8 | TRUE |
| Th.5 Cardano 3x3 vs LAPACK (100k matrices) | max \|dlambda\| = **1.49e-13** (paper: 1.696e-13) | TRUE |
| Th.4 Wasserstein-1 closed form vs exact coupling | 0.008894163506 vs 0.008894163506, diff **0.00e+00** | TRUE |
| Th.3 Gabor gradient bound sqrt(2g/e)+w | sup \|\|grad\|\| = 4.6447 <= bound 5.8578 | TRUE (bound holds, not tight) |
| Sec.4 pendulum, law of the LaSalle proof, from 0.3 rad | -> theta=0, theta_dot=0, \|u\|max 0.88 | TRUE (local) |
| Sec.4 hybrid controller, from hanging (pi) | **stays at pi**, u=0 | FALSE (no swing-up) |
| Sec.4 hybrid controller, from pi-0.4 | -> theta=-0.0129, saturated \|u\|=2 | TRUE (catches) |

Audit findings (the paper's own text/code, not the ideas):
- the LaSalle proof uses u_catch = -(3.0 sin + 1.6 theta_dot), but the controller section
  and the C kernel use -(1.7222 sin + 8.0402 theta_dot). The identity V_dot = -6.4 theta_dot^2
  only holds for the former. With the latter, V_dot is NOT sign-definite.
- at the hanging equilibrium the energy error is zero (E_err = V - 12), so the swing-up term
  vanishes -- measured: the controller parks the pendulum at pi instead of swinging it up.
- the LaSalle invariant set also contains theta = pi (theta_ddot = 0 there), while the paper
  claims it is reduced to {(0,0)}.
- C snippet bugs: `u_catch = -(1.7222f*s) + (8.0402f*th_dot)` (sign: positive velocity
  feedback); `cos(phi) + SPEAR_TWO_PI_3` instead of `cos(phi + SPEAR_TWO_PI_3)`.

Not verified: the 36 breakthrough latencies (BT tables), PSNR 319.91 dB video, audio/image
ns-per-sample -- hardware-specific or require the full C kernel on a specific bench.

## J-37 · INVARIANTS-NUMERIQUES-VRAM -- TRUE for the numerical invariants (CPU)

| invariant | measured | verdict |
|---|---|---|
| MLA absorption: score(q, c W_UK) == score(q W_UK^T, c) | max diff **8.88e-16** | TRUE (exact up to fp) |
| Chunked cross-entropy == full CE | 39.414521688156 == full; \|chunk - fp64 ref\| = **0.00e+00** | TRUE |
| peak logits memory N*V -> C*V | 1 024 000 -> 256 000 (4x at N=512, C=128; 32x at N=4096) | TRUE |
| INT4 KV-cache: \|Delta\|_inf <= S/2 | max err 0.2114 <= bound 0.2191 | TRUE (bound), 8x bandwidth |
| Blelloch/scalar log-formula scan == sequential | max diff **1.91e-12** | TRUE |
| Min-P sort-free mask == sorted-threshold mask | identical, 16/10000 kept | TRUE (exact) |
| RoPE phasor == cos/sin rotation | max diff **4.44e-16** | TRUE |
| Amdahl decomposition | S_global = **1.8550** (paper: 1.85x) | TRUE |

UNVERIFIABLE here: the GPU speedups (2.32x .. 452.61x on Tesla T4) -- this machine has no GPU.
Every L_inf = 0 invariant claimed in the table reproduces exactly; the speedups do not follow
from them and were not measured.
