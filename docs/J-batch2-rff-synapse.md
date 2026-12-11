# J-batch 2: Compact-RFF-NN (reproduced), SYNAPSE-LORA (not reproduced)

## J-17 · Compact Random-Fourier NN via greedy OMP -- TRUE (relative claim reproduced)
Random cosine features phi_j(x)=cos(w_j.x+b_j); greedily select 12 neurons from 20000 by OMP,
then exact ridge. Baseline: 12 random neurons.

| model | Train MSE | Test MSE |
|---|---|---|
| OMP-grafted (12 neurons) | 0.868 | **1.206** |
| random 12 neurons | 2.939 | 3.649 |

Selection beats random by **3.03x lower test error** -- confirms that OMP grafting finds far
better neurons than random. Absolute MSE is higher than the paper (0.019) because this used 12
cosine neurons without the 64-point coreset tuning; the relative result is the reproducible part.

## J-39 · XENO-SYNAPSE-LORA (exact O2 mean vs SGD) -- NOT reproduced
Family of 4000 random low-rank adapters W=AB (4x16), indexed by 32D response to 8 probes. Target
= a family member (+ perturbation). Exact O2 (Boltzmann mean) vs SGD on the same 8 noisy probes,
tested on 64 unseen 16D vectors.

| bandwidth | effective adapters | O2 Test MSE | SGD Test MSE |
|---|---|---|---|
| sigma=0.5 | 5 / 4000 | 3.59 | 1.59 |
| sigma=13.6 (calibrated) | 4000 / 4000 | 2.97 | 2.19 |

**The paper's 19.6x O2-over-SGD advantage is not reproduced**: O2 is worse than SGD at both
bandwidths. Mechanism: with a random-Gaussian adapter family the 32D response barely constrains a
64-parameter W, so the nearest adapters are misleading (too narrow) or the mean washes out (too
broad). The claimed advantage needs a family whose response->weight map is genuinely informative.
Honest verdict: UNVERIFIABLE with this family; the prior helps only under stronger structure.
