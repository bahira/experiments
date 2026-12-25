# TOP10-VAGUE2 — Résultats CI CPU (`tools/run_vague2_ci.py`, 10/10)

| ID | Mesure principale | Portée | Vérifié |
| :--- | :--- | :--- | :---: |
| `N-01` | BF16=`0.7055`, FP16=`0.8572`, FP32(rb)=`0.3533` | Synthétique CI | ✓ |
| `N-02` | MPPI 10 graines: `K=16` mean `1.78347` · `K=256` mean `0.23354` | Live CPU | ✓ |
| `N-03` | LES 5 graines (ref `128`): `n=32` errE=`0.2306` / eps=`0.1366` · `n=64` errE=`0.1282` / eps=`0.0634` (monotone=`True`) | Live CPU | ✓ |
| `N-04` | Heston 4 graines: `100`=`7.55541±0.00485` · `1600`=`7.65856±0.03362` | Live CPU | ✓ |
| `N-05` | `j03_pruned_kernel.py` rc=`0` | Live CPU | ✓ |
| `N-06` | M-02 K-sweep: peaked `K=16` `16/16` (pire rang `0`) · flat `K=16` `16/16` (pire rang `1`) | Synthétique (pas de poids Qwen) | ✓ |
| `N-07` | J-51 `D=128` cos=`0.8093` drift=`0.5837` → `D=256` cos=`0.9123` drift=`0.3936` | Live CPU (fallback NumPy) | ✓ |
| `N-08` | Prompt bench `v1.2` `n=6`: mean `10.33` (`9-11`) vs base `7.33` (`5-9`); `W1=9.33`, `W2=10.67`, `W3=10.0` | Audit archive (`PROMPT-BENCH-REAL2.md`) | ✓ |
| `N-09` | H(exp)=`2.5427` bits · prédit `0.6622` vs zlib `0.7049` (Δ=`0.0427`) | Live CPU | ✓ |
| `N-10` | Kepler `e=0.99` : RK4 fixe `1.01e+02` vs adaptatif `2.12e-07` (`650` pas) | Live CPU | ✓ |
