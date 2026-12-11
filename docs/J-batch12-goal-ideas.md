# J-batch 12: GOAL-mode ideas at reduced scale (J-34, J-16, J-28, J-10, ...)

## J-34 · XENO-AML-GRAPH (spectral heat-kernel forensics) -- PARTIALLY reproduced

M=4000 graphs of 40 nodes, 8 injected rings (C5..C8 + camouflage), NetLSD heat-trace
signature (64 log-spaced tau in [1e-2,1e2], z-scored), Gaussian-KDE queries, brute force.
tau range and normalization are INFERRED (the paper states neither).

| sigma | N_eff hub | N_eff ring | ratio | top-8 precision | top-8 recall |
|---|---|---|---|---|---|
| 0.05 | 1.0 | 1.0 | 1.0 | 0.52 | 0.59 |
| 0.10 | 1.0 | 1.0 | 1.0 | 0.52 | 0.59 |
| 0.25 | 4.3 | 1.0 | 4.3 | 0.52 | 0.59 |
| 0.50 | 20.7 | 1.0 | 20.7 | 0.52 | 0.59 |
| 1.00 | 98.7 | 1.0 | 98.7 | 0.52 | 0.59 |

- rings are FAR from the background: mean nearest ring->background distance **22.44**
  vs background->background **0.27**. The separation claim holds.
- but top-8 precision is 0.52, not 1.0: the rings are spread among themselves (different
  cycle sizes), so the paper's "isolating the exact 10 injected rings" does NOT reproduce.
- N_eff ratio peaks at 98.7 (sigma=1) vs the paper's ~6e4 (sigma=0.1) -- the mechanism
  (rings isolated, hubs dense) shows, the magnitude does not.
- the paper's own inconsistency (N_eff != e^{lnZ} for the hub) is noted in the spec; with
  my data N_eff = e^{entropy} is exactly what the definition says.

## J-16 · XENO-RADIANCE-CAUSTIC (certified tail pruning) -- EXACT & CERTIFIED, pruning fraction not reproduced

N=4096 surfels in 3D (1024 ring of radius 0.75 + 3072 background), beta=400 (sigma=0.05),
64 Morton-sorted blocks of 64, ball bounds, tail cutoff e^-28, exhaustive FP64 reference.

| query | RGB max error | lnZ error | blocks opened | certification gap | lnZ |
|---|---|---|---|---|---|
| ring | 2.22e-16 | 0.00 | 48.4% | -72.12 | 2.815 |
| background | 4.44e-16 | 2.22e-16 | 31.2% | -63.05 | 0.000 |
| interior | 0.00 | 0.00 | 54.7% | -46.91 | -5.861 |

- the pruned gather **equals the exhaustive one to machine precision** (2e-16), ln Z identical.
- certification: every pruned block's best weight is at least 47 below the running max
  (the rule requires 28) -- the pruning is provably safe, not just empirically fine.
- deterministic: two runs are **bit-identical**.
- ring lnZ 2.815 > background 0.000: the ring is the denser region.
- BUT 48.4% of blocks opened on the ring query (paper: 6.297% average at N=2^20, 32-D keys):
  at this scale/sigma the near-field mass is too extended to contract. The mechanism is
  reproduced, the contraction ratio is not.

## J-28 · XENO-ACOUSTIC-SURGERY (certified Dinkelbach) -- EXACT, pruning/suppression not reproduced

N=8192 unit-norm 64-D wavefronts, 512 chunks of 16, c0=0.01, 20 random draws, oracle =
exhaustive FP64 Dinkelbach.

- argmax mismatches vs oracle: **0/20** -- zero false negatives, the certified B&B is exact.
- Dinkelbach iterations: **3.6** (paper: 3) -- the convergence count reproduces.
- chunks opened per iteration: **51.8%** (paper: 51/65536 = 0.078%) -- the bound prunes far
  less at this scale.
- organ-intensity suppression: median **4.9x** (paper: 1,003,044x). With c0=0.01 flooring
  I_B, the suppression is capped near I_B(focus)/c0 -- which CONFIRMS the spec's suspicion
  that the paper's 1e6x excludes c0 (it reports 7.9e-7 << c0).
- target-amplitude retention: 0.647 (paper: 0.793).

## J-29 · XENO-SEISMIC-LOCATOR (Bayesian hypocenter by AABB B&B) -- EXACT, dropout trap demonstrated

32^3 grid, 8 surface stations, v(z)=6+0.05z, straight-ray closed-form travel times,
true event (-4, 22, 25), offline stations {2,5,7}, beta=4, blocks 4^3 (512 blocks).

- posterior (active mask): lat -3.79 +- 3.01, lon 22.16 +- 2.89, depth 24.1 +- 3.7 km
  vs true (-4, 22, 25) -- every axis within ~1 sigma.
- exactness vs brute force: max |mean diff| = **6.4e-14 km**, max |std diff| = 5.1e-13 km
  (paper claims 4.26e-14 oracle agreement).
- blocks opened: **25.78%** (paper: 0.708% at 3/16 offline) -- not reproduced; the simple
  per-station min/max bound prunes less than the paper's.
- **dropout trap demonstrated**: with Q_offline = 0 the naive posterior mean is
  **31.36 km** from the reference, vs **0.00 km** when the residual sum is restricted to
  the online stations (exact for any A, no rebuild).
- demix (Dinkelbach over an interferer at 3.5x): best lambda = **3.60** (true 3.5), but the
  recovered mean is still 12.19 km from the clean posterior mean -- as the paper itself
  admits, "restored is not located".

## Notes on scale reductions

- J-34: M=4000 graphs (paper 2^20), tau range inferred.
- J-16: N=4096 surfels in 3D (paper 2^20, 32-D keys).
- J-28: N=8192, 512 chunks (paper 1M, 65 536 chunks).
- J-29: 32^3 grid, 8 stations (paper 2^20, 16 stations).

## J-26 · XENO-METABOLIC-FBA -- Dinkelbach exact, certification sound, sampler gap real

N=100k modes from 6 metabolite / 10 reaction random networks (paper: 2^20, 32 reactions),
20 draws, vertex-enumerated polytope reference.

- Dinkelbach matches brute force on lambda and argmax in **20/20** draws; lambda updates
  are 1-3 (paper: "1-3 iterations" -- holds when updates, not Q-evaluations, are counted).
- knockout pruning: **0 false prunes** over 20 draws x 2 ensembles x 3125 boxes.
- but the sample optimum is strictly below the exact polytope optimum in **20/20** draws
  (mean gap 0.1389, max 0.3553): the certificate is over the samples, not the polytope.
- the continuous knockout ensemble is **vacuous**: no sampled mode lies on v_r = 0
  (undefined optimum 20/20); a sparse diagnostic sampler fixes that but is all-or-nothing.
- lift over the max-product corner: mean +3.0% (paper: +60%, itself a rounding artefact
  -- exact is +61.5%).

## J-27 · CRISPR -- BVH exact and pruning real, wall-clock slower than brute force

M=4096 / 65536 loci (paper: 2^20), 64-D weighted one-hot, beta=18, 5 guides.

- BVH partition function equals the brute sum: max rel. error **5.3e-16** (pass <= 1e-12).
- pruning is real: **0.63% / 0.05%** of leaves evaluated at M=4096 / 65536.
- but it is **slower** than vectorised brute force in numpy (47.6 ms vs 0.80 ms at M=4096)
  -- Python tree traversal dominates; the paper's C/AVX2 timings are not comparable.
- single-SNP Dinkelbach: converged in 4 iterations, argmax and ratio identical to brute
  force (1.604444). The 3.49e12 "selectivity" is degenerate (c0=1, A_wt=0), NOT the
  paper's 47x -- the solver is right, the objective choice is what makes it meaningless.

## J-30 · Zero-MCMC Exoplanet Retrieval -- zero-pad bias reproduced, active mask partial

32 bands, 64x64 grid (paper: 64 bands, 2^20), 4/32 masked, toy 3-Gaussian forward model,
exact grid posterior cross-checked by a 1e5-step Metropolis chain.

- zero-pad query: **1.52 dex, 587 K** off the posterior mean (lands on the grid corner),
  i.e. strongly biased -> reproduced.
- active mask: logCH4 within 1 sigma (0.70 dex < 0.738), but Teq sits on the grid boundary
  (500 K, ~1.4 sigma) -> **partial**; the posterior is very broad because the mask covers
  the whole CH4 core.
- pruning proxy goes the *wrong* way (A opens 1/64 tiles vs B 3/64) -- not reproduced; a
  tight-but-wrong zero-pad query prunes easily, so the proxy does not track quality.
- validated: grid posterior mean/std (-2.479, 1086.6)/(0.738, 408.7) agrees with MCMC
  (-2.457, 1112.9)/(0.734, 411.7), 86% acceptance.

## J-31 · Data-Driven LES Turbulence -- kernel beats baselines, paper numbers not reached

128^2 pseudo-spectral 2D DNS, N=16384 cells (paper: 2^20 patches, 3D), 32-D features,
Gaussian filter Delta=4, 90/10 split.

- kernel NW closure: mean rel. L2 error **0.1787** (aggregate 0.1982) vs Smagorinsky
  **1.0006**, zero model 1.0, linear LS 1.5862 (mean) -- the kernel clearly wins.
- retained fraction **2.099%** (paper: 0.148% chunks); latency **1.763 ms/query** on one
  thread (paper: 0.36 ms on 8 cores) -> pass criterion FAIL on retained and latency.
- error shrinks with N: **0.51 -> 0.28 -> 0.18** for N=1k -> 4k -> 14.7k.
- the paper's 0.84% error is not reproduced (different N, dataset, aggregation).
- DNS solver validated (energy drift 3.4e-10, divergence 1.1e-15); grid convergence
  n=64/128/256 is **inconclusive** (single short realization, condensate-dominated).

## J-32 · Anchor-Conditioned Protein Loop -- partial: beats the mean, loses to 1-NN

Synthetic single-basin C-alpha manifold, N=16384 (paper: 2^20), 384 held-out queries,
Kabsch on 16 anchors, 16 masked residues.

- kernel Loop-Middle-RMSD **0.1442 A** beats the unconditional mean R0 **0.2045 A**
  but loses to nearest neighbour R1 **0.1151 A** -> the "beats both" claim is **not
  supported**; h (median NN distance) over-smooths to Neff ~2044.
- AABB bound validated (0 violations), 99.86% chunks opened.
- the paper's 0.0039 / 0.0086 RMSDs, 2.708% opened and 1.63 ms are not comparable
  (undescribed manifold, units unstated).

## J-36 · XENO-HEAR-THE-DRUM -- O(2) cancellation reproduced, gauge only partial

128 shapes x rotations (paper: 2^20), 10 eigenvalues, 65x65 Dirichlet Laplacian, audio
error metric.

- O(2) averaging cancels the coefficients: unconstrained posterior mean ~0 (amplitude
  **0.00000** vs true 0.06488) -> reproduced.
- gauge (b2=0, a2>=0) recovers a2 = 0.04696 (72% of amplitude) but a3/b3 still cancel,
  because the posterior mass on the true rotations is only **0.112** (decoys as close as
  the truth at 5% noise) -> **partial**.
- pass criterion FAIL: E_unconstrained 1.3166, E_gauge 0.8939 (ratio 1.47 < 2; 0.8939 >
  0.25); 0/20 noise seeds pass. Rotation check PASS (1.24% < 2%).
- solver caveat measured: lambda1 of the unit disk is 3.74% low (staircase bias).

## J-10 · Sub-11ms Retrieval 1.074B / histogram softmax -- exactness reproduced, speed only partial

N=2^21 = 2,097,152 vectors, 4096 buckets, 256 codes (paper: 2^30, 65,536 buckets),
64-D, 200 random queries, brute-force FP64 reference.

- stage 1 (per-bucket exact max) is exact: |m_best - m_ref| = **0.00e+00** (paper 1.78e-15).
- stage 2 (256-bin histogram softmax) is exact: |lnZ_hist - lnZ_ref| = **3.55e-15**
  (paper: 1.63e-13) -- better than the paper's own agreement.
- top-1 bucket agreement **100%**.
- histogram terms: **906,084 nonzero (bucket, code) pairs vs N=2,097,152** -- only 2.3x
  fewer exp() terms overall, although it is 256 terms per surviving bucket vs the
  ~512 vectors there (the paper's 64x per-bucket claim holds). Why so many survivors:
  a RANDOM query spreads the score over all buckets, so the e^-28 cutoff keeps ~43%
  of the pairs; the pruning only bites when the query lies near the data manifold.
- wall-clock: **0.46x the brute force** (s1 12.8 ms + s2 61.2 ms vs 160.6 ms), i.e.
  faster, but nowhere near the paper's absolute sub-11 ms/WASM claim (not comparable
  hardware anyway).
- honest negatives: the 1 GiB footprint claim is about their 2^30 layout (mine is
  0.002 GiB of codes at 2^21); the 11 ms and 64x-per-bucket totals need their C kernel.



