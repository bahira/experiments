# TOP10-VAGUE2 — Résultats CI CPU (`tools/run_vague2_ci.py`)

| ID | Mesure principale | Vérifié |
| :--- | :--- | :---: |
| `N-01` | BF16=`0.7055`, FP16=`0.8572`, FP32(rb)=`0.3533` | ✓ |
| `N-02` | MPPI 10 graines: `K=16` mean `1.78347` · `K=256` mean `0.23354` | ✓ |
| `N-04` | Heston 4 graines: `100`=`7.55541±0.00485` · `1600`=`7.65856±0.03362` | ✓ |
| `N-05` | `j03_pruned_kernel.py` rc=`0` | ✓ |
| `N-09` | H(exp)=`2.5427` bits · prédit `0.6622` vs zlib `0.7049` (Δ=`0.0427`) | ✓ |
| `N-10` | Kepler `e=0.99` : RK4 fixe `1.01e+02` vs adaptatif `2.12e-07` (`650` pas) | ✓ |

Hors périmètre CPU léger : `N-03` (ensemble LES 5 graines), `N-06` (2e dataset réel Qwen), `N-07` (`D=256` projection), `N-08` (prompt bench LLM externe).
