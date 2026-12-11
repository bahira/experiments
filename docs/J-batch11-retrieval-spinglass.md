# J-batch 11: exact retrieval (J-09), bounded-cut spin glass (J-33)

Both attacked at reduced scale, with the paper's own caveats tested.

## J-09 · XENO-100M-BITBUCKET -- TRUE (exact) at reduced scale

64-bit bipolar vectors, continuous query, blocks of 16 with AND/OR bitmask + Hamming-centroid
bounds, exact argmax by descending the upper bound, Gibbs logZ(beta=10), brute force reference.
Scope: **N = 4M here** (the paper runs 100.66M in 768 MiB).

| data | argmax exact | argmax blocks opened | Gibbs opened | logZ err |
|---|---|---|---|---|
| clustered (4096 anchors, <=5 flips) | True | 21.70% | 32.05% | 0.0 (bound 1.4e-16) |
| uniform random | True | 27.64% | 61.84% | 0.0 (bound 4.6e-16) |

- the exact argmax is recovered in both cases -- the bounds are sound.
- the paper opens 3.108% (argmax) / 5.598% (Gibbs) at 100M; here 21.7% / 32.1% -- the same
  mechanism, less contraction (smaller N, simpler single-level blocks).
- the paper's caveat reproduces: uniform data prunes far less for Gibbs (61.8% opened vs 32.1%).
- **the MSD sort is essential**: without sorting the vectors into coherent chunks, the bounds
  never prune (measured: 100% opened). Sorting is the paper's key step.

## J-33 · XENO-TRILLION-40Q -- TRUE for the ground state, logZ not pruned

24 qubits (two 12-qubit halves), D_cut=4 boundary spins, chunk pairs 16x16 bounded by the
min of a box bound and a bilinear ball bound; the full 4096x4096 energy matrix is the reference.
Scope: **24 qubits / D_cut=4 here** (the paper does 40 qubits / D_cut=8).

- exact: Emin = -56.839049, lnZ(4.0) = 228.306531 over all 16 777 216 states.
- bounds valid: UB >= max of every pair, LB <= min of every pair.
- ground state: Emin = -56.839049 (exact match), **28/65536 chunk pairs evaluated = 99.96%
  pruned** (the paper: 99.99128% at 40 qubits).
- Gibbs at beta=4: **100% of pairs opened** -- with these simple bounds the thermal mass is too
  spread to contract; the paper's 5.6% relies on its 4-level hierarchy and tighter dual bound,
  which is not reproduced here.
- a first version descended the UPPER bound for a minimization (wrong); with the lower bound
  the ground state resolves exactly.
