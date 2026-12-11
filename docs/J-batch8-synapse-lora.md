# J-batch 8: XENO-SYNAPSE-LORA (J-39)

## J-39 · XENO-SYNAPSE-LORA -- reproduces ONLY under the manifold assumption

Setup: 4x16 adapter = 64D vector, 32 observable responses (8 probes x 4 outputs),
N=2^16 indexed adapters, sigma=0.25, isometric cosine expectation beta=40, compared to
80-step SGD and a ridge reference on the SAME 8 shots; test MSE on 64 unseen 16D inputs.
Means over 5 seeds (one seed varies a lot -- a single draw was misleading).

| indexed family | SGD 80 steps | isometric retrieval | ratio |
|---|---|---|---|
| full-rank (intrinsic dim 64) | 0.1362 +- 0.0194 | 0.1169 +- 0.0154 | **1.2x** (within noise) |
| 8D manifold (intrinsic dim 8)  | 0.1305 +- 0.0168 | 0.0134 +- 0.0095 | **9.7x** |

- the paper's claimed 19.6x advantage does NOT reproduce for a general adapter family:
  with a full-rank family the isometric expectation is a shrunk posterior mean and
  barely beats SGD.
- it DOES reproduce on a low-dimensional adapter manifold (9.7x, error bars far apart):
  that is exactly the "manifold-prior recovery" the paper relies on -- the claim is
  conditional on the family being low-dimensional, which the abstract does not stress.
- ridge == SGD here (both converge to the analytic posterior mean), so the retrieval
  gain comes purely from the manifold prior, not from the search.
Scope: N=2^16 vs the paper's 2^20; latency (20-60 ms CPU numpy) is not comparable to the
paper's C build (1.45-1.93 ms) -- not verified.
