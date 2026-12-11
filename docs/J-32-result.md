# J-32 result — reduced-scale CPU experiment

Spec: `docs/goal/J-32-spec.md` (section 3).
Script: `top10/j32_protein_loop.py` (numpy + stdlib only).
Command: `python top10\j32_protein_loop.py`
Seed: 0 (fixed, reproducible). Platform: Windows, CPU, no GPU, no downloads.

## Scale and nature of the test

- **Reduced scale**: N = 2^14 = 16,384 (the paper claims N = 2^20 = 1,048,576), split 16,000 library / 384 held-out queries.
- **Synthetic manifold**: this is a stand-in, not the paper's manifold (which is not described in the paper). Base = 32 Cα on a circular arc with adjacent distance 3.8 Å; conformation = base + Σ_{k=1..4} 2^-k sin(πkj/31) v_k (v_k ~ N(0,I3)), then bond lengths renormalised to 3.8 Å.
- Where the spec was silent I made and document these choices:
  - Arc curvature is not fixed by the spec. I used a **semicircle** (angular span π), which gives R = 37.513 Å.
  - "Kabsch-align each on the 16 anchor residues" needs a reference: I aligned every conformation (library and queries) to the **base anchor residues**.
  - `h` = median nearest-neighbour anchor distance **within the 256 sampled library points**.
  - The AABB pruning is reported as open fraction and checked for bound validity; the headline metric uses the exact kernel (the pruned estimate was also computed and agrees because 99.86% of chunks open).

## Real output (verbatim from the run)

```
========================================================================
J-32 reduced-scale CPU experiment -- SYNTHETIC manifold
  N = 16384 = 2^14   (paper: 2^20)   library 16000 / queries 384   seed 0
  base arc: semicircle span 3.142 rad, R = 37.5130 A, adjacent = 3.8 A
  max |bond - 3.8| after generation: 1.599e-14 A
  anchors 16 res (0..7,24..31) = 48 coords; masked 16 res (8..23) = 48 coords
  h = median NN anchor distance (256 samples) = 0.31778 A
  mean Neff = 2044.2474 ± 1077.3293   (min 7.2816, max 4618.3062)
  AABB chunks of 128: opened 99.860% (sd 2.732%)   max |lb - actual| = 0.000e+00 (must be <= 0)
  per-query kernel wall time: 58.2083 ± 39.2465 ms  (NOT comparable to 1.63 ms)
------------------------------------------------------------------------
  method        Loop-Middle-RMSD (A)      Anchor-RMSD (A)
  oracle        0.0000 ± 0.0000           0.0000 ± 0.0000
  R0            0.2045 ± 0.0788           0.1333 ± 0.0576
  R1            0.1151 ± 0.0579           0.0262 ± 0.0083
  kernel        0.1442 ± 0.0686           0.0449 ± 0.0133
  kernel_pruned 0.1442 ± 0.0686           0.0449 ± 0.0133
------------------------------------------------------------------------
  kernel beats R0: True   kernel beats R1: False
  claim supported (kernel beats both clearly): False
========================================================================
```

(RMSD values are in Å. R0 = unconditional library-mean loop, R1 = nearest neighbour by anchor distance, oracle = the query itself.)

## Verdict per claim

| Claim (spec §3 / §2) | Verdict | Evidence |
|---|---|---|
| Kernel posterior beats the unconditional mean R0 | **reproduced** | kernel 0.1442 Å vs R0 0.2045 Å |
| Kernel posterior beats nearest neighbour R1 | **not reproduced** | kernel 0.1442 Å vs R1 0.1151 Å (R1 is better) |
| "Claim supported iff kernel beats both R0 and R1 clearly" | **not supported** | beats R0 but loses to R1 |
| AABB bound is a valid lower bound on anchor distance | **reproduced** | max(lb − actual) = 0 over all queries/chunks (never positive) |
| Paper Anchor-RMSD = 0.0039, Loop-Middle-RMSD = 0.0086 | **not reproduced / not comparable** | different (undescribed) manifold and scale; our kernel gives anchor 0.0449 Å, loop 0.1442 Å |
| Paper Neff = 1.8629 | **not comparable** | S and estimator undefined in the paper; ours is the kernel ESS, mean 2044.2 |
| Paper opened-chunks = 2.708% | **not comparable** | ours is 99.860% at h = 0.318 Å and N = 2^14; the paper's kernel/chunk parameters are unstated |
| Paper latency 1.63 ms | **not comparable** | our per-query wall time is 58.21 ms on CPU/numpy; hardware, N and implementation differ |

### Reading of the negative result

At the spec-mandated bandwidth (h = 0.318 Å, the median NN distance among 256 samples), the kernel is much wider than the typical nearest-neighbour distance in the full 16,000-point library (R1's mean anchor RMSD is only 0.026 Å). It therefore averages ~2000 effective neighbours and over-smooths: it improves on the global mean but cannot match the single closest conformation. This is a property of the specified h, not a coding error (see validation below).

## Self-validation

- Oracle query superposed on itself gives Loop-Middle-RMSD and Anchor-RMSD exactly 0.0000 → the Kabsch alignment and RMSD code are correct.
- R1 has smaller Anchor-RMSD (0.0262) than R0 (0.1333), as expected for the nearest neighbour → the anchor metric is consistent.
- Bond lengths after generation deviate from 3.8 Å by at most 1.6e-14 Å.
- AABB lower bound never exceeds the true minimum chunk distance (max violation 0).

## What was NOT tested

- The paper's actual loop manifold, dataset, or any real PDB loops (the paper itself defers real-PDB loops to future work).
- The XPv4 kernel, AABB-L2 marginalization internals and `xpv4_query_masked` (no code, math or parameters are given).
- The paper's numbers at N = 2^20, its 1.63 ms latency, 2.708% open fraction, Neff = 1.8629, or its 0.0039 / 0.0086 RMSDs (hardware, implementation and units are unstated).
- Sensitivity of the kernel to h (the spec fixes h; only that value was run).
- GPU behaviour, memory footprint, and anything requiring downloads.
