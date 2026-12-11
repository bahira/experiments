# MASTER -- every experiment

_47 experiments across 10 domains · 46 done · 0 running · 1 blocked · repo `bahira/experiments` · dashboard https://bahira.github.io/experiments/_

Every number comes from a real run. Negative results are kept. Statuses: done = measured, blocked = needs a resource.

## attention  (3)

### ✅ G-2 · XPv4 real at longer context (T=8960)
**metric:** `int8 4/16, FP32 16/16, speedup 30x`
Failure count independent of context length; pruning speedup grows with context.
_agent `sentinel` · 2026-12-11 · report `G-2-xpv4-longer-context.md`_

### ✅ I-08 · Extract real (Q,K,V) heads
**metric:** `D=128 (2-head concat), T=4096`
Qwen2.5-0.5B-Instruct, real forward+weights+RoPE. Native head_dim 64.
_agent `sentinel` · 2026-12-10 · report `I-08-qkv-extraction.md`_

### ✅ I-09 · XPv4 argmax on real Q,K,V
**metric:** `4/16 int8, 0/16 int4, 16/16 FP32`
Cause isolated to tier-0 key quantization in the argmax probe. Pruning itself is sound (speedup kept).
_agent `sentinel` · 2026-12-10 · report `I-09-xpv4-real-data.md`_

## compression  (7)

### ⛔ G1 · ZipNN roundtrip bit-exact?
**metric:** `UNVERIFIED`
75% of bytes differ; multiset changes; u16 reads inconsistent -> unsafe decompress buffer in the mingw build. Needs an official wheel.
_agent `sentinel` · 2026-12-10 · report `G1-zipnn-roundtrip.md`_

### ✅ G2-G4 · Fair 1-thread throughput + N-run stats
**metric:** `xeno 46 < zipnn 103 ~ zstd3 109 MB/s`
Ratios deterministic & cross-checked. Huge run variance (turbo/throttle).
_agent `sentinel` · 2026-12-10 · report `G2-G4-fair-thread-stats.md`_

### ✅ I-02 · XENO BF16 vs zstd/lzma on Qwen2.5-0.5B
**metric:** `ratio 0.6664 (bit-exact)`
169 tensors, 987.9 MB. zstd-19 0.7714, lzma-9 0.7078. XENO ~76-107x faster.
_agent `sentinel` · 2026-12-10 · report `I-02-safetensors-result.md`_

### ✅ I-03 · E=0 / degenerate buckets
**metric:** `bit-exact, floor 0.5031`
All-zero, constant, two-symbol, uniform blocks: no crash, exact roundtrip.
_agent `sentinel` · 2026-12-10 · report `I-03-e0-edge-cases.md`_

### ✅ I-04 · ZipNN baseline (same checkpoint)
**metric:** `ratio 0.6661 @ 296 MB/s`
Ties XENO on ratio and is ~5.6x faster. XENO does not dominate ZipNN.
_agent `sentinel` · 2026-12-10 · report `I-04-zipnn-result.md`_

### ✅ I-06 · L3 vs DRAM honest measurement
**metric:** `compressed paths ALU-bound`
XENO decompress flat ~0.4 GB/s while raw falls 5.81->2.99 GB/s (L3->DRAM). '1.05-1.27x' NOT confirmed on this CPU.
_agent `sentinel` · 2026-12-10 · report `I-06-l3-vs-dram-result.md`_

### ✅ J-05 · XENO-SHANNON-RD (RD frontier)
**metric:** `0 points below Shannon, gap +0.845 bits`
Gaussian source, Lloyd-Max 1-8 bits: every empirical (rate,distortion) point respects R(D)=0.5log2(s2/D); scalar quantizer is 0.845 bits suboptimal on average.
_agent `sentinel` · 2026-12-11 · report `J-batch3-bounds-shannon.md`_

## control  (2)

### ✅ J-19 · XENO-MPPI (CartPole swing-up)
**metric:** `CPU steady 0.706 (K=400); T4 10-seed sweep all NEGATIVE (-0.14/-0.06/-0.20)`
MPPI swings the pole up vs random (0.017), 45 deg residual at K=400; but the K=100/400/800 steady rewards are non-monotone -- single-seed variance dominates, more rollouts do not reliably help. Colab T4 (torch 2.14.1+cu130), 10 seeds x (K=100/400/1000): means -0.136+-0.651, -0.059+-0.641, -0.198+-0.571 -- the spread (~0.6) is larger than any K effect and the means are negative, so neither more compute nor the CPU's positive reward is reproduced; K does not reliably help.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ R-2 · MPPI control on CartPole swing-up
**metric:** `steady reward 0.706 vs random 0.017`
Energy-shaped MPPI (K=400,H=100) swings the pole up to ~45deg from upright. -cos cost failed (worse than random); energy shaping is the lever. Not fully stabilized upright.
_agent `sentinel` · 2026-12-11 · report `R2-mppi.md`_

## finance  (2)

### ✅ J-25 · XENO-HESTON-COV (stochastic-vol pricing)
**metric:** `closed 8.6378 vs MC 8.6698+-0.018 (1.77 SE)`
Gil-Pelaez closed form vs full-truncation Euler MC, BS limit matched to 7e-6; discretization audit at 4 step counts shows no bias above MC noise. Stochastic vol moves the price -0.278 vs flat BS.
_agent `sentinel` · 2026-12-11 · report `J-batch9-xpv4-heston.md`_

### ✅ R-3 · Heston pricing vs closed form
**metric:** `8.6378 vs MC 8.6698+/-0.018 (1.77 SE)`
Closed form validated against Black-Scholes in the xi->0 limit (diff 7e-6). Stochastic vol changes price -0.278 vs flat-vol BS.
_agent `sentinel` · 2026-12-11 · report `R3-heston.md`_

## generative  (3)

### ✅ J-12 · XENO-SCHRODINGER-FLOW (flow matching)
**metric:** `energy dist 0.0058 vs noise 0.236 (97.5%)`
Conditional flow matching on two-moons: energy distance 97.5% closer than untransported noise, mean/std match the target; converged by ~50 Euler steps (0.0069), plateau after. Flow-matching seed, not the full Schrodinger bridge.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ J-14 · Repulsive Partition-Function Ascent (void discovery)
**metric:** `NN 1.76x, log-density -11.7`
Anti-Hopfield probe flees cluster to a void: NN dist 0.61->1.08, log-density +16.4->+4.7 over 18 steps. N=65k (paper 1M), same behaviour smaller magnitude.
_agent `sentinel` · 2026-12-11 · report `J-batch-blind-krr-repulsive.md`_

### ✅ R-4 · Flow matching 2D (Schrodinger-Flow seed)
**metric:** `energy dist 0.0063 vs 0.2360 (97.3% closer)`
Velocity field transports N(0,I) to two-moons; generated moments match target. 2D toy, 2000 steps.
_agent `sentinel` · 2026-12-11 · report `R4-flow-matching.md`_

## lid  (2)

### ✅ J-13 · XENO-RICCI-DIMENSION (LID per layer)
**metric:** `LID 809 (L3) -> 2.46 (L24), median 5.88`
Levina-Bickel MLE on 1921 Qwen2.5-0.5B tokens (embed dim 896): early layers are essentially full-dimensional (809 at L3), then the representation compresses with depth to ~2.5; stable across k=5/10/20.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ R-1 · Local intrinsic dimension of embeddings
**metric:** `median LID ~2 (mean unstable)`
Levina-Bickel per layer. Median ~1.7-2.3 (low intrinsic dim vs 896). Mean unreliable: repeated text -> near-duplicate points break the MLE.
_agent `sentinel` · 2026-12-11 · report `R1-lid.md`_

## ml  (19)

### ✅ J-06 · XENO-FMM-64D (multipole kernel sum)
**metric:** `5.6x @D=2, 1.0x @D=8/64`
Multipole speedup collapses with dimension: 5.6x fewer interactions at D=2, none at D=8 or 64 (curse of dimensionality), error ~1e-2 throughout. Honest negative for high D.
_agent `sentinel` · 2026-12-11 · report `J-batch6-fmm-synth.md`_

### ✅ J-07 · Tensor-Train contraction (bound-pruned)
**metric:** `exact 3.2e-13; low-rank 51x smaller`
TT inner product exact vs dense; random tensor full-rank (no win), low-rank(2) tensor 80 vs 4096 elements (51x) at 1e-14.
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-08 · Arbitrary-subset marginalization over 1M
**metric:** `exact; 45-3257x faster than brute`
2^20 joint: vectorized marginal matches brute force exactly for every subset; 45x-3257x faster. Full marginal = 1.0.
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-11 · Greedy Rank-1 CP tensor pursuit
**metric:** `monotone 0.95->0.61; HOSVD exact@R8`
Greedy CP error decreases monotonically but is far worse than HOSVD at matched rank (HOSVD exact at R=8, greedy 0.61 at R=10). Simple but suboptimal.
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-17 · Compact Random-Fourier NN (greedy OMP grafting)
**metric:** `OMP test MSE 1.206 vs random 3.649 (3.03x)`
12 neurons selected by OMP from 20000 cosine features + exact ridge, beats 12 random neurons 3x on unseen test. Absolute higher than paper (coreset not tuned).
_agent `sentinel` · 2026-12-11 · report `J-batch2-rff-synapse.md`_

### ✅ J-18 · Zero-Epoch Local Kernel Ridge Regression
**metric:** `best KRR 0.091 (gamma=0.1) vs MLP 0.0093`
Swept k, lambda, gamma: the calibrated gamma was the failure mode (0.091 at gamma=0.1 vs 2.27 at the median-NN gamma). Even at its best, local KRR is ~10x worse than a trained MLP on this smooth 4D target -- the zero-epoch claim is not supported.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ J-20 · Program-Synth (enumerate & prune)
**metric:** `54 unique candidates, exact fit`
Semantic dedup by value-signature: synthesized (b + a*a) from 25 I/O examples in 54 unique candidates, matches all examples.
_agent `sentinel` · 2026-12-11 · report `J-batch6-fmm-synth.md`_

### ✅ J-21 · XENO-CAUSAL-RUNG3 (do & counterfactual)
**metric:** `Rung-2 err 2e-3; Rung-3 = Rung-2`
SCM X->Z->Y: Rung-2 do(Z) matches analytic 3z (max err 0.0022); Rung-3 abduction-action-prediction matches the interventional mean (max diff 0.0011).
_agent `sentinel` · 2026-12-11 · report `J-batch6-fmm-synth.md`_

### ✅ J-22 · XENO-DP-ORACLE (Laplace mechanism)
**metric:** `ratio <= e^eps exact; std=sqrt2/eps`
DP guarantee verified: density ratio between neighbours never exceeds e^eps; noise std exactly sqrt2/eps; MAE ~ 1/eps tradeoff.
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-23 · XENO-KESSLER-ORBIT (Kepler 2-body)
**metric:** `closure 2e-13, dE/dL ~1e-13`
RK4 one period a=1 e=0.3: orbit closes to 2e-13 (4th-order convergence), energy & angular momentum conserved ~1e-13, analytic E=-0.5 matched.
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-24 · XENO-3BODY-CHAOS (Lyapunov)
**metric:** `energy drift 6e-13, Lyapunov 0.113>0`
Three-body RK4: energy & momentum conserved to ~1e-13; nearby trajectories diverge exponentially (lambda~0.113) = chaos confirmed.
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-28 · XENO-ACOUSTIC-SURGERY (certified Dinkelbach)
**metric:** `0/20 oracle mismatch; 3.6 iters; 51.8% chunks/iter`
N=8192 unit-norm 64-D wavefronts, 512 chunks (paper 1M, 65536), c0=0.01. Argmax matches the exhaustive FP64 oracle on all 20 draws; Dinkelbach iterations 3.6 vs the paper's 3. Organ-intensity suppression is 4.9x median (paper 1e6x) -- with c0 flooring I_B, confirming the paper's 1e6x excludes c0. Target retention 0.647 vs 0.793.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-29 · Sub-Millisecond Bayesian Hypocenter Inversion
**metric:** `posterior exact 6.4e-14 km; dropout trap 31.36 km vs 0.00`
32^3 grid, 8 stations, 3 offline (paper 2^20, 16). Posterior mean/std match brute force to 6.4e-14/5.1e-13 km; the naive Q_offline=0 trap is 31.36 km off while the active-mask residual is 0.00. 25.78% blocks opened vs 0.708%. Demix lambda 3.60 vs true 3.5 but the mean stays 12.19 km off (restored is not located).
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-33 · Exact Bounded-Cut Spin-Glass (24 qubits)
**metric:** `Emin exact, 99.96% pairs pruned`
24 qubits / D_cut=4 (paper: 40 qubits / D_cut=8): ground state -56.839049 exact with 28/65536 chunk pairs evaluated (99.96% pruned); logZ(beta=4) not pruned with simple bounds (100% opened).
_agent `sentinel` · 2026-12-11 · report `J-batch11-retrieval-spinglass.md`_

### ✅ J-34 · Spectral Heat-Kernel Forensics (graph anomaly)
**metric:** `ring-bg dist 22.44 vs 0.27; top-8 prec 0.52; N_eff ratio 98.7`
M=4000 graphs, 8 injected rings, NetLSD signature (tau range inferred). Rings are far from the background (22.44 vs 0.27) but top-8 precision is 0.52, not the paper's 1.0, and the N_eff ratio peaks at 98.7 vs ~6e4 claimed. The paper's N_eff != e^{lnZ} inconsistency is confirmed.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-35 · XENO-KNOT-B3 (Fibonacci braiding)
**metric:** `power-trace invariant 4.6e-16; T-fid 0.997@L16`
Power traces are exact conjugacy invariants (57 distinct spectra/2000 braids); T-gate fidelity rises with braid length then plateaus (random search, not the paper compiler).
_agent `sentinel` · 2026-12-11 · report `J-batch3-bounds-shannon.md`_

### ✅ J-37 · INVARIANTS-NUMERIQUES-VRAM
**metric:** `L_inf=0 invariants on CPU; T4 speedups scan 30420x, minp 8.02x, tree 24.77x, rmsnorm 2.07x`
MLA absorption 9e-16, chunked CE exactly equal (4x peak logits), INT4 KV bound S/2 holds (8x bandwidth), Blelloch scan 2e-12, Min-P mask identical, RoPE 4e-16, Amdahl 1.855 = claimed 1.85. T4 (torch 2.14.1+cu130) measured: scan 30419.9x vs 452.61 claimed (BUT L_inf = nan -- the parallel-scan formula overflows, so the speedup is NOT valid), minp 8.02x vs 3.39 (masks identical), tree 24.77x vs 17.68 (L_inf 9.5e-7), fused RMSNorm Triton 2.07x vs 5.39 (L_inf 7.2e-7); Amdahl with the measured numbers 1.812 vs 1.855.
_agent `sentinel` · 2026-12-11 · report `J-batch7-spear-invariants.md`_

### ✅ J-38 · GROUNDED-SPEAR (E8, Cardano, W1)
**metric:** `E8 4-design exact; Cardano 1.5e-13; W1 exact`
sum r r^T = 60 I8 exactly over 240 roots; E8 fast decoder = brute force; Cardano 3x3 vs LAPACK 1.5e-13; Wasserstein-1 closed form = exact coupling. Pendulum: proof law stabilizes, hybrid law parks at hanging (swing-up never engages).
_agent `sentinel` · 2026-12-11 · report `J-batch7-spear-invariants.md`_

### ✅ J-39 · SYNAPSE-LORA (isometric retrieval vs SGD)
**metric:** `9.7x on 8D manifold; 1.2x full-rank`
Isometric beta=40 expectation over 2^16 adapters (5 seeds): 9.7x lower test MSE than 80-step SGD when the adapter family lies on an 8D manifold, only 1.2x (within noise) for a full-rank family. The paper's 19.6x needs the manifold prior; ridge == SGD.
_agent `sentinel` · 2026-12-11 · report `J-batch8-synapse-lora.md`_

## plato  (3)

### ✅ P1-P4 · Plato's Key on real hidden states (same family)
**metric:** `cosine 0.9968, top-8 99.8%`
Qwen base<->instruct, Procrustes fit on train, evaluated held-out. Neuron adjustment +0.0116.
_agent `sentinel` · 2026-12-10 · report `P1-P4-plato-real.md`_

### ✅ P5 · Plato's Key cross-family (Qwen<->distilgpt2)
**metric:** `cosine -0.003 -> 0.854`
Different tokenizers & dims: char-alignment + PCA D=64 + Procrustes. Top-8 retrieval 65%.
_agent `sentinel` · 2026-12-10 · report `P1-P4-plato-real.md`_

### ✅ P6 · Per-layer transfer
**metric:** `best L1 (0.9997)`
Transfer is highest in the earliest layers, decays mid-depth.
_agent `sentinel` · 2026-12-10 · report `P6-perlayer.md`_

## retrieval  (4)

### ✅ J-04 · DUAL_BOUNDS (AABB ∩ ball pruning)
**metric:** `0 false negatives; ball invariant, AABB not`
Dual lower bound valid over 400 trials (0 FN), ball bound rotation-invariant (1.8e-15) vs AABB (0.337). Tightness 0.10 = loose on isotropic data (as the paper admits).
_agent `sentinel` · 2026-12-11 · report `J-batch3-bounds-shannon.md`_

### ✅ J-09 · Exact Continuous-Query Retrieval (bitmask + Hamming bounds)
**metric:** `argmax exact; 21.7% blocks opened (4M)`
At N=4M (paper: 100M): exact argmax recovered, 21.7% of blocks opened clustered / 27.6% uniform, Gibbs 32% / 62%, logZ error 0. Sorting into coherent chunks is essential -- unsorted, nothing prunes.
_agent `sentinel` · 2026-12-11 · report `J-batch11-retrieval-spinglass.md`_

### ✅ J-10 · Sub-11ms Retrieval / Histogram Softmax over RQ vectors
**metric:** `exact m_best 0, lnZ 3.55e-15; 0.46x brute time; 906k terms`
N=2^21, 4096 buckets, 256 codes (paper 2^30, 65536), 200 random queries. Stage-1 per-bucket max exact, stage-2 256-bin histogram softmax exact to 3.55e-15 (paper 1.63e-13), top-1 100%. Terms 906k vs N=2.1M (2.3x; it is 256 per surviving bucket = the paper's 64x per bucket, but a random query keeps ~43% of pairs). Faster than brute force (0.46x) yet far from the absolute ms claim.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-15 · XENO-BLIND-ISOMETRY (isometry-preserving search)
**metric:** `argmax invariant; R recoverable cos=1.0`
Secret rotation on real Qwen 64D embeddings: argmax identical, ball bound invariant to 2.9e-8 rel (fp64), AABB NOT invariant (12.32 shift), R recovered by Procrustes (5e-14). Obfuscation, not encryption.
_agent `sentinel` · 2026-12-11 · report `J-batch-blind-krr-repulsive.md`_

## vision  (2)

### ✅ J-16 · RADIANCE (certified caustic tail pruning)
**metric:** `RGB err 2.2e-16; certification gap -47 (rule needs -28)`
N=4096 surfels in 3D (paper 2^20, 32-D keys), 64 Morton blocks. The pruned gather equals exhaustive to machine precision, runs are bit-identical, ring lnZ 2.815 > background 0.000. But 48.4% of blocks open on the ring query vs the paper's 6.3% -- the contraction is not reproduced at this scale.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ P7 · Plato's Key on brain MRI images
**metric:** `cosine -0.01 -> 0.67, top-8 92% (2169 imgs)`
resnet18 <-> mobilenet_v2 on real brain MRI (achuash/brain_mri_slices, all 2169). Modality-agnostic. (400-img subset: 0.62, top-8 98%.)
_agent `sentinel` · 2026-12-11 · report `P7-brain-mri.md`_

---
Generated by `gen_master.py` from `feed.json`. Do not edit by hand.