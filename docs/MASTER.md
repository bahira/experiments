# MASTER -- every experiment

_114 experiments across 10 domains · 114 done · 0 running · 0 blocked · repo `bahira/experiments` · dashboard https://bahira.github.io/experiments/_

Every number comes from a real run. Negative results are kept. Statuses: done = measured, blocked = needs a resource.

## attention  (14)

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
The 16/16 needs the FP32 rerank: the cause is the final election on exact scores, not the argmax probe (corrected 2026-12-13 in the report; the earlier 'tier-0 quantization' cause was retracted). Pruning itself is sound (speedup kept).
_agent `sentinel` · 2026-12-10 · report `I-09-xpv4-real-data.md`_

### ✅ J-02-int4 · XPv4 argmax vs key precision (int8 vs int4, with/without rerank)
**metric:** `rerank 16/16 at D=32/64/128; no rerank D=128: int8 4/16, int4 0/16`
Full 4096-token scan reproduces XPv4 hits 6/6: the argmax loss comes from key quantization, not page pruning. With XP_FP32_RERANK int4 equals int8 (16/16, min_cos 1.0, max_dlogZ <= 6e-5); without rerank int4 is worse on values (min_cos 0.962 vs 0.995 at D=128).
_agent `sentinel` · 2026-12-13 · report `J02-int4-vs-int8.md`_

### ✅ J-02-root · Root cause of XPv4 4/16 hits at B=16
**metric:** `true token opened 16/16, elected 4/16; FP32 probe + rerank 16/16`
Verdict B: the true-max token is opened and exactly scored but not elected -- the final election compares the int8 probe m_best with the FP32 chunk max using a strict >. With an exact FP32 probe and rerank, hits = 16/16; exact probe with int8 chunk pass stays 4/16.
_agent `sentinel` · 2026-12-13 · report `J02-root-cause.md`_

### ✅ J-03-dual · J-03 dual (ellipsoid) vs ball bound: false negatives and pruning
**metric:** `0 false negatives in 108 runs; opened 82.6% ell vs 93.7% ball at delta=1e-2`
T=65536, 16 clusters, 27 cells x 2 bounds x 2 tolerances: no false negative, max rel error 2.99e-06 (delta=1e-4) and 7.72e-04 (delta=1e-2). The ellipsoid prunes more on average (17.4% vs 6.3% at 1e-2) but is not always tighter (1/27 cell worse); at 1e-4 it still opens 97.3% on average. No speed gain measured.
_agent `sentinel` · 2026-12-15 · report `J03-dual-bound.md`_

### ✅ M-02 · XPv4 exact argmax at int8 cost without FP32 rerank
**metric:** `best int8-only 4/16; rerank 16/16`
Negative: no int8-only variant reaches 16/16 (baseline 4/16, min-first margins 4/16, KTD 1/16). The int8 key error is a positive selection bias (winner's curse), not a constant offset; KTD cuts the key-error std 1.548 -> ~0.42 but opens more chunks (3196 vs 2907). Rerank FP32 gives 16/16.
_agent `sentinel` · 2026-12-13 · report `M02-int8-exact.md`_

### ✅ M-02-topk · XPv4 exact argmax via int8 top-K shortlist + exact rescore
**metric:** `16/16 hits at B=16 (FP32 parity) with K=16; cost never below int8 (+0-12%, noisy machine)`
The int8 score error (std 1.548) exceeds the exact top-1/top-2 gaps (0.005-0.24) and is always positive at the winner (winner's curse), so no constant bias correction works. Fix: per-thread top-K=16 int8 shortlist during the probe and chunk pass, then exact FP32 rescoring of <=64 candidates per query (~3% extra MACs). Hits B=1/8/16: 1/1, 8/8, 16/16 (int8 baseline 1/1, 2/8, 4/16); cos/dlogZ/ck unchanged. K sweep: K=8 13/16, K=10 15/16, K=12+ 16/16. Not a worst-case proof: a valid per-token bound (tau~22-26) covers ~1800 tokens, so exactness is empirical (worst int8 rank 10-11).
_agent `sentinel` · 2026-12-15 · report `M02-int8-probe.md`_

### ✅ M-07 · XPv4 quality vs context length T
**metric:** `hits 1/1, 2/8, 4/16 at every T; speedup non-monotone 6.2-25.2x`
T=2048/4096/8192/8960: hits, min_cos 0.994773 and max_dlogZ 1.70679 are identical at all T; ck 1695 at T=2048 and 2907 from 4096. XPv4 median time 6.62 -> 9.90 ms, RSS 6.7 -> 16.9 MB; the speedup median is not monotone and varies by more than a factor 2.
_agent `sentinel` · 2026-12-13 · report `M07-long-context.md`_

### ✅ M-07-actions · XPv4 long context on CI: hits/speedup vs T (Actions)
**metric:** `hits invariant 1/1, 2/8, 4/16; speedup 1.0x -> 3.0x (T=2048 -> 8960)`
Run 49515648218 on ubuntu-latest, 4 T in one pass: hits and min_cos 0.994773 identical at all T; ck 1695 at T=2048 then 2907. FP32 speedup at B=16 grows 1.0x/1.4x/2.7x/3.0x for T=2048/4096/8192/8960 because ck is capped while brute force grows linearly; XPv4 memory 0.58-2.56 MiB vs FP32 2.0-8.8 MiB.
_agent `sentinel` · 2026-12-15 · report `M07-long-context-actions.md`_

### ✅ M-08 · Ellipsoid dual bound for XPv4 block pruning
**metric:** `0 false negatives; pruned 6.1% -> 31.7% at delta=1e-2 (d=64, B=8)`
Exhaustive check over every block: the ellipsoid support-function bound is never violated (12 configs x 2 tolerances). At delta=1e-4 pruning stays near zero; at delta=1e-2 it rises (d=64,B=8: 6.1% -> 31.7%; d=16,B=8: 7.0% -> 23.9%) with rel error ~6e-4. At B=64 the ball is tighter than the ellipsoid.
_agent `sentinel` · 2026-12-13 · report `M08-j03-dual-bound.md`_

### ✅ M-14 · XPv4 int8 probe atlas over layers and heads (Qwen2.5-0.5B)
**metric:** `mean hits 92.97%, min 1.66% (L0 H8); L0 32.9%, L1 73.4%`
24 layers x 14 heads x 2048 queries against the FP32 argmax: layer 0 is worst (32.9%), layers 1-2 degraded (73.4%, 86.9%), a second dip at L8 (78.9%); deeper layers 94-99.5%. The error depends on the head (L0 H8 1.7% vs L0 H7 89%).
_agent `sentinel` · 2026-12-14 · report `M14-xpv4-atlas.md`_

### ✅ M-17 · AVX-512 vs AVX2 integer kernel invariant
**metric:** `4096 cases x 2 functions, 0 diffs (SDE emulation)`
dot_i16_i8_128 and ub_box_dot_128 compiled for AVX-512 and run under Intel SDE (Cascade Lake): 4096 cases each, 0 mismatch against the scalar reference; native AVX2 matches too. AVX-512 native silicon untested (the CPU has none).
_agent `sentinel` · 2026-12-13 · report `M17-avx512.md`_

### ✅ N-05 · J-03: bound-pruned kernel materialized -- pruning costs more than it saves
**metric:** `pruned kernel 6.8-16.6x slower than brute force (median); bound alone 2.3-12.8x brute`
science/j03_pruned_kernel.py skips closed blocks (no score, exp or V access) with an iterative s_max refinement that provably converges to the published mask; 0 false negatives and the 12 rel errors / opened rates reproduce J03-dual-bound.md at delta=1e-2. T=65536, 6 cells (d=16/32/64, B=8/16), 3 interleaved repeats: the pruned kernel is always slower than the plain matvec (3.9-26.6x across 4 runs), because the per-block bound alone already costs 2.3-12.8x brute force and 68-95% of blocks stay open.
_agent `sentinel` · 2026-12-15 · report `J03-pruned-kernel.md`_

## compression  (10)

### ✅ E8 · Is the XENO bf16 ratio ~2/3 a property of the format or of LLM weights?
**metric:** `bf16 payloads dense 0.629-0.686 (LLM range 0.6651-0.6673); raw fp16 dense 0.964-1.0005; structured 0.5031-0.5103; small high-entropy 1.2991; resnet18 all 21 weights 0.6725`
Same codec rules as e07 on non-LLM sources. bf16 (f32-rounded) and fp16->bf16 agree to 0.0009 on all 8 shared sources: gaussian 0.6622, lowrank 0.6670, tiny noise 0.6624-0.6625, resnet18 activations 0.658-0.686, and all 21 resnet18 weight tensors aggregated 0.6725 (23.36 MB, zstd 0.7660) - the 1.2991 conv1 inflation is a small-tensor header effect. The ~2/3 invariance is a property of the bf16 payload (shared-exponent redundancy), not of trained weights. Raw fp16 (out-of-design format, bits through the uint16 codec): XENO 1.0005 on dense synthetic sources vs zstd 0.54-0.92 - XENO does not compress fp16, consistent with M50 opt-125m 1.0007. NOT universal: structured data hits the 0.5031 floor (zstd 0.0138 on one-hot). 28 rows, 3 dtypes, 0.02-23.36 MB. N-09 analytic model (xeno_cross.h read): ratio = P*(0.5 + H/16 + 0.0031 + 1.5*P_exc), H = exponent-code entropy; predicts all 11 original sources within 0.0011 (H 2.54 gaussian, 2.01 uniform, 0 constant; padding P=1.741 explains 1.2991; format bound 0.751) - the 2/3 is now derived, not only observed.
_agent `sentinel` · 2026-12-15 · report `E8-ratio-invariance.md`_

### ✅ G1 · ZipNN roundtrip bit-exact?
**metric:** `bit-exact on official wheel 0.1.1 (4 dtypes + weight matrix)`
On the mingw build (0.5.4) the roundtrip was NOT bit-exact: 75% of bytes differed and u16 reads were inconsistent -> unsafe decompress buffer. With the official wheel (zipnn 0.1.1, pip --only-binary) the roundtrip is bit-exact for float32, float16, uint8, int16 and a weight-like matrix (ratios 1.17-3.06). The old verdict was a build problem, not ZipNN.
_agent `sentinel` · 2026-12-10 · report `G1-zipnn-roundtrip.md`_

### ✅ G2-G4 · Fair 1-thread throughput + N-run stats
**metric:** `xeno 46 < zipnn 103 ~ zstd3 109 MB/s`
Ratios deterministic & cross-checked. Huge run variance (turbo/throttle).
_agent `sentinel` · 2026-12-10 · report `G2-G4-fair-thread-stats.md`_

### ✅ I-02 · XENO BF16 vs zstd/lzma on Qwen2.5-0.5B
**metric:** `ratio 0.6664 (bit-exact)`
169 tensors, 987.9 MB. zstd-19 0.7714, lzma-9 0.7078. XENO ~76-107x faster. opt-125m (M-50, M50-opt125m.md): bf16 payload XENO 0.6673 vs zstd 0.7736 vs lzma 0.7109 (the bf16 ratios generalize across models); raw fp16 payload XENO 1.0007 vs zstd 0.9189 -- the codec is bf16-specific.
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

### ✅ J-05-scaleup · Shannon rate-distortion frontier at larger N
**metric:** `0 points below Shannon; mean gap +0.947 bits at N=800k`
N=800,000, b=1..8: 8 points, 0 below R(D), mean gap +0.9470 bits (default N=400,000 +0.8446); N=2,000,000: 0 below, +0.8472. Memory <= 104.6 MB; the gap measures the scalar quantizer's suboptimality, not the bound.
_agent `sentinel` · 2026-12-13 · report `J05-scaleup.md`_

### ✅ M-23 · XENO vs ZipNN on LFM3-1.7B (Llama-3 substituted)
**metric:** `XENO 0.6651 vs lzma 0.7043, ZipNN 0.7125, zstd-19 0.7720 (raw 3457.2 MB)`
Same checkpoint, same tensor selection. XENO roundtrip bit-exact, 566.7 MB/s vs 274.2 MB/s for ZipNN (official wheel 0.1.1, zstd+bg4, no delta). XENO ratio stable across models: 0.6664 (Qwen2.5-0.5B), 0.6673 (opt-125m bf16), 0.6651 (LFM3-1.7B). Llama-3 substituted: HF access denied without the Meta license.
_agent `sentinel` · 2026-12-15 · report `LFM3-xeno-vs-zipnn.md`_

## control  (2)

### ✅ J-19 · XENO-MPPI (CartPole swing-up)
**metric:** `CPU steady 0.706 (K=400); T4 10-seed sweep all NEGATIVE (-0.14/-0.06/-0.20)`
MPPI swings the pole up vs random (0.017), 45 deg residual at K=400; but the K=100/400/800 steady rewards are non-monotone -- single-seed variance dominates, more rollouts do not reliably help. Colab T4 (torch 2.14.1+cu130), 10 seeds x (K=100/400/1000) in J-T4-gpu-results.md: means -0.136+-0.651, -0.059+-0.641, -0.198+-0.571 -- the spread (~0.6) is larger than any K effect and the means are negative, so neither more compute nor the CPU's positive reward is reproduced; K does not reliably help. 5-seed CPU sweep (means only, M36-mppi-12seeds.md:22): K=100 +0.592, K=400 -0.096, K=800 +0.585 -- seed spread dwarfs any K effect, some seeds fail (-0.8) and others reach ~1.0; per-K std not archived (the Actions txt now holds the 12-seed run). 12-seed rerun (M36-mppi-12seeds.md): K=100 +0.026+-0.717, K=400 +0.225+-0.695, K=800 +0.220+-0.703 -- the ordering changed again, confirming seed noise over any K effect. (T4 numbers measured in J-T4-gpu-results.md.)
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ R-2 · MPPI control on CartPole swing-up
**metric:** `steady reward 0.706 vs random 0.017`
Energy-shaped MPPI (K=400,H=100) swings the pole up to ~45deg from upright. -cos cost failed (worse than random); energy shaping is the lever. Not fully stabilized upright. Same measurement as J-19 (kept as a separate reproduction entry).
_agent `sentinel` · 2026-12-11 · report `R2-mppi.md`_

## finance  (2)

### ✅ J-25 · XENO-HESTON-COV (stochastic-vol pricing)
**metric:** `closed 8.6378 vs MC 8.6698+-0.018 (1.77 SE)`
Gil-Pelaez closed form vs full-truncation Euler MC, BS limit matched to 7e-6 (European call; the spec asks exotic options and Greeks, not measured here); discretization audit at 4 step counts shows no bias above MC noise. Stochastic vol moves the price -0.278 vs flat BS.
_agent `sentinel` · 2026-12-11 · report `J-batch9-xpv4-heston.md`_

### ✅ R-3 · Heston pricing vs closed form
**metric:** `8.6378 vs MC 8.6698+/-0.018 (1.77 SE)`
Closed form validated against Black-Scholes in the xi->0 limit (diff 7e-6). Stochastic vol changes price -0.278 vs flat-vol BS. Same measurement as J-25 (kept as a separate reproduction entry); the 1.77 SE was later shown to be one-seed noise (M20-heston-bias.md).
_agent `sentinel` · 2026-12-11 · report `R3-heston.md`_

## generative  (3)

### ✅ J-12 · XENO-SCHRODINGER-FLOW (flow matching)
**metric:** `energy dist 0.0058 vs noise 0.236 (97.5%)`
Conditional flow matching on two-moons: energy distance 97.5% closer than untransported noise, mean/std match the target; converged by ~50 Euler steps (0.0069), plateau after. Flow-matching seed, not the full Schrodinger bridge.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ J-14 · Repulsive Partition-Function Ascent (void discovery)
**metric:** `NN 1.76x, log-density -11.7`
Anti-Hopfield probe flees cluster to a void: NN dist 0.61->1.08, log-density +16.4->+4.7 over 18 steps. N=65k (paper 1M), same behaviour smaller magnitude. Beta sweep (J14-scaleup.md): NN ratio 1.55-1.82x and logZ -2.13 to -33.65 for beta 10-80, saturating at 50-80.
_agent `sentinel` · 2026-12-11 · report `J-batch-blind-krr-repulsive.md`_

### ✅ R-4 · Flow matching 2D (Schrodinger-Flow seed)
**metric:** `energy dist 0.0063 vs 0.2360 (97.3% closer)`
Velocity field transports N(0,I) to two-moons; generated moments match target. 2D toy, 2000 steps. Same experiment as J-12 (0.0058 here-range, 97.5%): the two runs differ only by noise (kept as a separate reproduction entry).
_agent `sentinel` · 2026-12-11 · report `R4-flow-matching.md`_

## lid  (3)

### ✅ J-13 · XENO-RICCI-DIMENSION (LID per layer)
**metric:** `LID 809 (L3) -> 2.46 (L24), median 5.88`
Levina-Bickel MLE on 1921 Qwen2.5-0.5B tokens (embed dim 896): early layers are essentially full-dimensional (809 at L3), then the representation compresses with depth to ~2.5; stable across k=5/10/20. Scope: this is the Levina-Bickel LID, not the Ricci-curvature dimension estimator the spec describes (XENO-RICCI-DIMENSION.md) - the substitution is a scope reduction.
_agent `sentinel` · 2026-12-11 · report `J-batch10-partial-completion.md`_

### ✅ M-19 · LID on a second model (Qwen2-0.5B-Instruct)
**metric:** `same shape; peak 809.33 (M1) vs 121.49 (M2) at L3; median 5.88 vs 4.56`
Same Levina-Bickel procedure (T=4096, k=10, 1921 tokens): LID vs k has the same shape (diff <= 0.29 for k>=4), early spike then compression to ~2.5. The exact peak is model-specific (~6.7x lower on M2), so 809 is neither an artifact nor universal.
_agent `sentinel` · 2026-12-14 · report `M19-lid-2models.md`_

### ✅ R-1 · Local intrinsic dimension of embeddings
**metric:** `median LID ~2 (mean unstable)`
Levina-Bickel per layer. Median ~1.7-2.3 (low intrinsic dim vs 896). Mean unreliable: repeated text -> near-duplicate points break the MLE.
_agent `sentinel` · 2026-12-11 · report `R1-lid.md`_

## ml  (58)

### ✅ B-ablate-ci · brainlab: ablate-ci
**metric:** `refusal_before=0.85, refusal_after=0.8, ppl_before=5.01601121822993`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-ablate-l14-40prompts · brainlab: ablate-L14-40prompts
**metric:** `refusal_before=0.85, refusal_after=0.8, ppl_before=4.59`
CI models job 151161322408 on a 4-core Linux runner
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-ablate-layer23-null · brainlab: ablate-layer23-null
**metric:** `refusal_before=0.875, refusal_after=0.875, ppl_before=4.6289`
run before the layer-range fix; superseded by the next run
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-certified-eval-gate · brainlab: certified-eval-gate
**metric:** `see artifact`
gate.py --demo re-run by the auditor on 2-core CPU
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-corpus-dedup · brainlab: corpus-dedup
**metric:** `messages=454, tokens_total=203216, exact_dup_messages=17`
Exact dups by sha256 of normalized text; near-dups greedy over 5-token shingles; token saving counted on dropped messages.
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-determinism · brainlab: determinism
**metric:** `loss_a=1.2660009, loss_b=1.2660009, abs_diff=0.0`
controls.py --mode determinism
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-gate-calibration · brainlab: gate-calibration
**metric:** `see artifact`
certificate vs paired bootstrap scored against the known effect; cert_coverage is precision (correct | fires), boot_fp is only over true-null trials
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-gibbs-pauli · brainlab: gibbs-pauli
**metric:** `ground_energy_err=1.7763568394002505e-15, lnz_err_closed=2.6062707547680475e-11, lnz_err_brute=2.6048496692965273e-11`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-kernel-local-frontier · brainlab: kernel-local-frontier
**metric:** `global_ridge_mse=0.02167791797693859, mean_baseline_mse=0.2500027777777778, topk_exact_check=0.0`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-noise-floor · brainlab: noise-floor
**metric:** `same_seed_max_abs_diff=0.0, same_seed_argmax_agreement=1.0, diff_seed_kl=0.0`
controls.py --mode noise
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-omp-random-features · brainlab: omp-random-features
**metric:** `omp_mse=0.007223939869923164, random_mse=0.1088848258142069, ratio_random_over_omp=15.07277576707806`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-plato-adjoint · brainlab: plato-adjoint
**metric:** `64_rank32_scale_fit=1.2388242511683143, 64_rank32_scale_true=1.85, 64_rank32_r2_fit=0.59536489248609`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-plato-square-pair · brainlab: plato-square-pair
**metric:** `donor_layer=16, recv_layer=16, n_test=60`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-plato-square-pair-1-5b · brainlab: plato-square-pair-1.5B
**metric:** `donor_layer=16, recv_layer=16, n_test=40`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-plato-square-pair-ci-700 · brainlab: plato-square-pair-CI-700
**metric:** `r2_identity_L16=0.97, r2_fitted_L16=0.88, r2_random_L16=-1.048`
CI models job 151161322408
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-pshufb-lut-port · brainlab: pshufb-lut-port
**metric:** `ratio_pshufb_over_gather=1.48, gather_Gweight_s=0.66, pshufb_Gweight_s=0.98`
2-core i7-7660U, machine loaded by 2 model jobs; ratio measured within the same process
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-sparse-qsim · brainlab: sparse-qsim
**metric:** `top20_nonzero=128, top20_norm=0.9999999999999999, top20_sparse_bytes=1536`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-xl-parity · brainlab: xl-parity
**metric:** `cases=25, pass=18, fail=7`
xl_parity.py run by a subagent; xeno-lang clone untouched
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-xnt-plato · brainlab: xnt-plato
**metric:** `raw_bytes=268800, packed_bytes=181181, ratio=0.6740364583333334`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ B-xpv4-index · brainlab: xpv4-index
**metric:** `build_s=0.46925323699997534, o1_agree_full=30, lnz_err_full=2.842170943040401e-14`
CI models job
_agent `brainlab` · 2026-12-18 · report `brainlab-REPORT.md`_

### ✅ J-06 · XENO-FMM-64D (multipole kernel sum)
**metric:** `5.6x @D=2, 1.0x @D=8/64`
Multipole speedup collapses with dimension: 5.6x fewer interactions at D=2, none at D=8 or 64 (curse of dimensionality), error ~1e-2 throughout. Honest negative for high D.
_agent `sentinel` · 2026-12-11 · report `J-batch6-fmm-synth.md`_

### ✅ J-07 · Tensor-Train contraction (bound-pruned)
**metric:** `exact 3.2e-13; low-rank 51x smaller`
TT inner product exact vs dense; random tensor full-rank (no win), low-rank(2) tensor 80 vs 4096 elements (51x) at 1e-14. Rank sweep (J07-scaleup.md): exactness holds at every rank (<=2.4e-13 to r=16), but TT contraction is faster than dense only at r=1 (1.48x); the real win is storage (2.6-1024x smaller; 7x at r=16).
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-08 · Arbitrary-subset marginalization over 1M
**metric:** `exact; 45-3257x faster than brute`
2^20 joint: vectorized marginal matches brute force exactly for every subset; 45x-3257x faster. Full marginal = 1.0.
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-11 · Greedy Rank-1 CP tensor pursuit
**metric:** `monotone 0.95->0.61; HOSVD exact@R8`
Greedy CP error decreases monotonically but is far worse than HOSVD at matched rank (HOSVD exact at R=8, greedy 0.61 at R=10). Simple but suboptimal. Multi-init does not help (J11-scaleup.md): best mean gain -0.38% vs ~10x larger seed spread; hypothesis: the weakness is the missing joint ALS refinement.
_agent `sentinel` · 2026-12-11 · report `J-batch4-tt-cp-marginal.md`_

### ✅ J-17 · Compact Random-Fourier NN (greedy OMP grafting)
**metric:** `OMP test MSE 1.206 vs random 3.649 (3.03x)`
12 neurons selected by OMP from 20000 cosine features + exact ridge, beats 12 random neurons 3x on unseen test (spec: N=2^20 and D in R^16; here N=20000, D=8). Absolute higher than paper (coreset not tuned). Sweep (J17-scaleup.md): at equal feature count OMP approximates the kernel WORSE than random (ratio 0.80-0.89x at 3/6/12/24 features) - OMP fits f, not the kernel.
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
DP guarantee verified for the Laplace mechanism (the spec describes the exponential mechanism): density ratio between neighbours never exceeds e^eps; noise std exactly sqrt2/eps; MAE ~ 1/eps tradeoff. Composition (J22-scaleup.md): the exact composed eps of two Laplace mechanisms = min(eps1, eps2) (+-4e-5), while the naive sum is 50-83% loose for that pooled output (round-2 check, docs/bench/prompt-bench/PROMPT-BENCH-REAL2.md:12-15: for the standard joint composition the sum is exact at delta=0, and at delta>0 it overestimates by 25-37%).
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-23 · XENO-KESSLER-ORBIT (Kepler 2-body)
**metric:** `closure 2e-13, dE/dL ~1e-13`
RK4 one period a=1 e=0.3: orbit closes to 2e-13 (4th-order convergence), energy & angular momentum conserved ~1e-13, analytic E=-0.5 matched. Scope: the spec targets a 1M-body screening; this is a 2-body Kepler orbit.
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-24 · XENO-3BODY-CHAOS (Lyapunov)
**metric:** `energy drift 6e-13, Lyapunov 0.113>0`
Three-body RK4: energy & momentum conserved (drift 5.95e-13 / 1.82e-14); nearby trajectories diverge exponentially (lambda~0.113) = chaos confirmed. Scope: the spec headline numbers are not reproduced; measured here are conservation and a positive Lyapunov exponent.
_agent `sentinel` · 2026-12-11 · report `J-batch5-dp-kessler.md`_

### ✅ J-26 · XENO-METABOLIC-FBA (Dinkelbach + box pruning, reduced scale)
**metric:** `Dinkelbach exact 20/20; 0 false prunes; lift +3.0%`
N=100,000, 10 reactions, 20 draws, 3,125 boxes: exact lambda and argmax match brute force 20/20; continuous prune fraction 100%, sparse diagnostic mean 5.0%, 0 false prunes; polytope-vs-sample gap mean 0.1389. The certificate's selectivity is untested; runtime 54.6 s.
_agent `sentinel` · 2026-12-11 · report `J-26-result.md`_

### ✅ J-28 · XENO-ACOUSTIC-SURGERY (certified Dinkelbach)
**metric:** `0/20 oracle mismatch; 3.6 iters; 51.8% chunks/iter`
N=8192 unit-norm 64-D wavefronts, 512 chunks (paper 1M, 65536), c0=0.01. Argmax matches the exhaustive FP64 oracle on all 20 draws; Dinkelbach iterations 3.6 vs the paper's 3. Organ-intensity suppression is 4.9x median (paper 1e6x) -- with c0 flooring I_B, confirming the paper's 1e6x excludes c0. Target retention 0.647 vs 0.793. Harder medium (M-42, J28-hetero.md): noise is the driver -- 8 clusters at noise 0.02->0.10 opens 51.8%->26.1% of chunks and suppression rises 4.9x->9.5x; 64 clusters at noise 0.02 opens 53.7%; 64 clusters at noise 0.10 gives 23.8% and 14.9x. 0/20 oracle mismatch in every cell.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-29 · Sub-Millisecond Bayesian Hypocenter Inversion
**metric:** `posterior exact 6.4e-14 km; dropout trap 31.36 km vs 0.00`
32^3 grid, 8 stations, 3 offline (paper 2^20, 16). Posterior mean/std match brute force to 6.4e-14/5.1e-13 km; the naive Q_offline=0 trap is 31.36 km off while the active-mask residual is 0.00. 25.78% blocks opened vs 0.708%. Demix lambda 3.60 vs true 3.5 but the mean stays 12.19 km off (restored is not located). Real Parkfield station geometry (M-43, J29-real-stations.md): inference stays exact (3.6e-14 km) and the active-mask residual is still 0.00, demix gap halves (6.28 km), but pruning degrades to 41.41% blocks opened (vs 25.78%) and the depth posterior std triples (9.8 vs 3.7 km) - a near-linear real network is the worst case for pruning.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-30 · Reduced-scale exoplanet transmission retrieval (active mask)
**metric:** `zero-pad bias 1.521 dex / 586.6 K; active mask Teq 1.4 sigma`
32 bands, 64x64 grid, 4/32 masked channels: the zero-pad query lands 1.521 dex / 586.6 K from the posterior mean and fails 1-sigma coverage; the active mask is within 1 sigma for logCH4 (0.701 dex) but Teq (on the 500 K edge) is ~1.4 sigma off. Active mask opens 3/64 tiles vs 1/64 (pruning proxy not reproduced). Grid posterior agrees with 1e5-step MCMC.
_agent `sentinel` · 2026-12-11 · report `J-30-result.md`_

### ✅ J-31 · SGS LES closure by isometric kernel regression (2D, reduced)
**metric:** `kernel err 0.1787 vs Smagorinsky 1.0006; retained 2.099%`
128x128 DNS, N=16,384 patches, 32-D features: mean relative L2 error 0.1787 (median 0.1251), 2.099% retained, 1.763 ms/query; error shrinks with N (0.5097 at 1k, 0.2765 at 4k). Pass criterion FAIL on retained <1% and <1 ms. Grid convergence n=64/128/256 is inconclusive.
_agent `sentinel` · 2026-12-11 · report `J-31-result.md`_

### ✅ J-33 · Exact Bounded-Cut Spin-Glass (28 qubits)
**metric:** `Emin exact, 99.99% pairs pruned at 28 qubits`
24/26/28 qubits (paper: 40 qubits / D_cut=8): ground state exact at every size (brute-force match), 99.96/99.997/99.99% chunk pairs pruned, 12.1/25.6/229.0 s, 0.5/2.1/6.1 GB peak. 30 qubits needs ~26 GB -> does not fit. logZ(beta=4) still 100% opened: not pruned with simple bounds. (26/28-qubit results in J33-scaleup.md.)
_agent `sentinel` · 2026-12-13 · report `J-batch11-retrieval-spinglass.md`_

### ✅ J-34 · Spectral Heat-Kernel Forensics (graph anomaly)
**metric:** `ring-bg dist 22.44 vs 0.27; top-8 prec 0.52; N_eff ratio 98.7`
M=4000 graphs, 8 injected rings, NetLSD signature (tau range inferred). Rings are far from the background (22.44 vs 0.27) but top-8 precision is 0.52, not the paper's 1.0, and the N_eff ratio peaks at 98.7 vs ~6e4 claimed. The paper's N_eff != e^{lnZ} inconsistency is confirmed. Real graphs (M-45, J34-real-graphs.md): top-8 precision drops to 0.00 (variable size) or 0.16 (fixed 30 nodes) vs 0.52 synthetic -- the detector does not generalize to real graphs, while the N_eff ratio stays high (367 / 19), which confirms it is a poor separation statistic.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ J-35 · XENO-KNOT-B3 (Fibonacci braiding)
**metric:** `power-trace invariant 4.6e-16; T-fid 0.997@L16`
Power traces are exact conjugacy invariants (57 distinct spectra/2000 braids); T-gate fidelity rises with braid length then plateaus (random search, not the paper compiler). Scale-up (J35-scaleup.md): 58 knots (4 named, 8 I, 6 Ix2, 40 random) + 8000 stress words to length 1000, max error 9.5e-13 against 4 independent paths (spectral, Newton recurrence, exact determinant, unitarity).
_agent `sentinel` · 2026-12-11 · report `J-batch3-bounds-shannon.md`_

### ✅ J-36 · XENO-HEAR-THE-DRUM gauge experiment (reduced)
**metric:** `E unc 1.3166 vs gauge 0.8939; 0/20 seeds pass`
128 entries (8 shapes x 16 rotations), 10 eigenvalues, 5% noise: O(2) averaging cancels the coefficients (amplitude 0.00000 vs true 0.06488); the canonical gauge recovers a2 = 0.04696 but not a3/b3. Pass criterion E_unc > 2*E_g and E_g < 0.25 fails (0/20); rotation check 1.2387% (<2%).
_agent `sentinel` · 2026-12-11 · report `J-36-result.md`_

### ✅ J-37 · INVARIANTS-NUMERIQUES-VRAM
**metric:** `L_inf<=1.91e-12 invariants on CPU (7.2e-7 on T4 RMSNorm); T4 speedups scan 2500x, minp 10.27x, tree 25.90x, rmsnorm 2.07x; T4 speedups scan 2500x, minp 10.27x, tree 25.90x, rmsnorm 2.07x`
MLA absorption 9e-16, chunked CE exactly equal (4x peak logits), INT4 KV bound S/2 holds (8x bandwidth), Blelloch scan 2e-12, Min-P mask identical, RoPE 4e-16, Amdahl 1.855 = claimed 1.85. T4 (torch 2.14.1+cu130) measured with finite L_inf on every claim: overflow-free scan 2500.03x vs 452.61 claimed (L_inf 6.0e-7), minp 10.27x vs 3.39 (masks identical), tree 25.90x vs 17.68 (L_inf 9.5e-7), fused RMSNorm Triton 2.07x vs 5.39 (L_inf 7.2e-7, kernel not tuned); Amdahl with the measured numbers 1.821 vs 1.855. An earlier v1 scan reported 30419.9x with L_inf = nan (formula overflow) and is discarded. (T4 speedups measured in J-T4-gpu-results.md.)
_agent `sentinel` · 2026-12-11 · report `J-batch7-spear-invariants.md`_

### ✅ J-38 · GROUNDED-SPEAR (E8, Cardano, W1)
**metric:** `E8 4-design exact; Cardano 1.5e-13; W1 exact`
sum r r^T = 60 I8 exactly over 240 roots; E8 fast decoder = brute force; Cardano 3x3 vs LAPACK 1.5e-13; Wasserstein-1 closed form = exact coupling. Pendulum: proof law stabilizes, hybrid law parks at hanging (swing-up never engages).
_agent `sentinel` · 2026-12-11 · report `J-batch7-spear-invariants.md`_

### ✅ J-39 · SYNAPSE-LORA (isometric retrieval vs SGD)
**metric:** `9.7x on 8D manifold; 1.2x full-rank`
Isometric beta=40 expectation over 2^16 adapters (5 seeds): 9.7x lower test MSE than 80-step SGD when the adapter family lies on an 8D manifold, only 1.2x (within noise) for a full-rank family. The paper's 19.6x needs the manifold prior; ridge == SGD.
_agent `sentinel` · 2026-12-11 · report `J-batch8-synapse-lora.md`_

### ✅ J-52 · SHARP-P: exact spin-glass DOS -> all thermodynamics (#P)
**metric:** `30 qubits (2^30 states) in 29.5 s: Z(DOS) = Z(direct) at 6e-16, Omega_GS exact, S(0) = N ln2, F <= Emin`
One complete enumeration gives the exact density of states (discrete couplings -> energies on the 0.25 grid -> lossless histogram), and from it Z(beta), F, <E>, S, Cv, Omega_GS and magnetizations <sigma_i> for ANY beta without re-running. The 2^nA x 2^nB energy matrix is never materialized (row chunks), so 30 qubits fits in a few MB. Verifications at 24q and 30q: Z from the DOS equals Z summed directly over states (4.9e-16 / 6.0e-16), F <= Emin at every beta, S >= 0, S(0) exactly N ln2, m_i -> unique ground-state signs as beta grows (1.3e-3 at beta=8), Cv peak at beta*=0.477 (24q) / 0.338 (30q).
_agent `sentinel` · 2026-12-15 · report `J52-sharp-p.md`_

### ✅ J-53 · LORENZ96-KOOPMAN: EDMD operator, closed-loop without PDE calls
**metric:** `mean cos 0.9960 over 20 steps vs persistence 0.8499; cost per step 1.0x (no speedup)`
Lorenz-96 (n=40, F=8, RK4) -> EDMD on a quadratic dictionary (861 observables, 3000 pairs): closed-loop prediction uses only K @ Psi(x), zero PDE/RHS calls at inference. cos 1.0000/1.0000/1.0000/0.9570 at steps 1/5/10/20 (persistence 0.9990/0.9752/0.8961/0.5878), never worse. Honest negatives: the Koopman step is NOT faster than the PDE here (0.797 vs 0.806 ms, x1.0 - the Lorenz-96 RHS is cheap while the dense 861x861 matvec is not), and the loop diverges past the horizon (chaos). One seed, one horizon.
_agent `sentinel` · 2026-12-15 · report `J53-koopman.md`_

### ✅ J-54 · HOLOGRAPHIC-CRYPT: exact MAP decoding + calibrated soft-LLR at finite length
**metric:** `exact MAP == syndrome decoder within noise (2000 trials); posteriors calibrated on non-tied words; 29% block error at the Shannon limit (n=20)`
Random binary [20,10] code (dmin 4) over a BSC, every codeword enumerated: ML exact, posterior per bit exact, LLR exact soft output. Block error at p=0.02/0.05/0.08/0.10/0.11/0.12/0.15: 0.0065/0.0475/0.156/0.208/0.293/0.326/0.4805, equal to the syndrome decoder within noise. Shannon limit for R=0.5 is p*=0.111, yet at p=0.11 the block error is already 29% - the finite-length gap at n=20 with dmin=4. Calibration: 6 of 7 |LLR| bins match the predicted 1/(1+e^|LLR|) within sampling noise; the residual excess is a distance-tie artifact (19% of words), not a posterior error - non-tied words calibrate 0.399 vs 0.403.
_agent `sentinel` · 2026-12-15 · report `J54-ml-decoding.md`_

### ✅ J-55 · TWIN-SELECTIVITY: exact max of a bilinear ratio, Dinkelbach + pruning
**metric:** `lambda = 2.691472056149 = brute force (0 ulp); 4 iterations; 31.7% blocks opened; x10.6 vs full passes`
N=1M keys in 256 clusters, D=64: max_t <Qon,Kt>/(<Qoff,Kt>+c0) with c0 = -min off + 1 keeping the denominator positive. The inner argmax is linear in Kt, so the corpus box+ball block bounds prune it exactly at every Dinkelbach iteration. Pruned result equals the brute-force ratio to 0.00e+00. Honest negative kept: with c0=1 (denominator crossing zero) Dinkelbach does not converge - a measured 2-cycle between 4.3856 and -0.5034 - so the positivity hypothesis is not cosmetic. First experiment where pruning yields a real speedup (M-08/N-05 were slower).
_agent `sentinel` · 2026-12-15 · report `J55-twin-selectivity.md`_

### ✅ M-20 · Heston MC bias: real or single-seed noise?
**metric:** `400 steps, 4 seeds: +0.06 SE (not 1.77); 100 steps: +4.0 SE discretization bias`
Closed-form reference is stable to 9 decimals over 3 quadrature refinements (8.637773). At 400 steps the registry's +1.77 SE is one seed's fluctuation: 4 other seeds average +0.000168 +- 0.002883 (+0.06 SE, signs mixed). At 100 steps there IS a systematic bias +0.0077 +- 0.0019 (+4.0 SE, all seeds positive), consistent with O(dt) Euler discretization; it extrapolates to +0.0019 at 400 steps, compatible with the measured +0.0002. At 1600 steps (Actions) 4 seeds average -0.0168 +- 0.0077 (-2.2 SE, carried by 2 of 4 seeds): the positive bias is gone but a negative one is not established - seed dispersion (0.0077) is the same size as the bias.
_agent `sentinel` · 2026-12-15 · report `M20-heston-bias.md`_

### ✅ M-21 · J-31 LES: 3 subgrids vs DNS reference per resolution
**metric:** `err vs n=256: E 5.1/25.6/0.4 %, eps 9.2/17.4/2.3 % (n=32/64/128); no monotone convergence`
2D pseudo-spectral NS, T=10, shared IC, nu=1e-4, alpha_fric=0.2 (k<=2). Errors measured against the finest run (n=256), itself not a converged DNS. Non-monotone: n=64 is worse than n=32 (energy err 25.6% vs 5.1%, seed 0); the Richardson order changes sign between seeds (energy -0.30/+5.84 seed 0, +4.19/-2.60 seed 1). The earlier 3-grid negative result is reproduced (p=-5.83 energy, -3.40 dissipation). One realization per grid: chaotic trajectory divergence dominates the comparison.
_agent `sentinel` · 2026-12-15 · report `M21-les-subgrids.md`_

### ✅ M-22 · Exoplanet active-mask retrieval with a second species (H2O)
**metric:** `molecule ~1 sigma (0.93 CH4 / 0.99 H2O); Teq 1.49 / 1.53 sigma`
Same toy model, grid and noise seed, mask moved to H2O: both posteriors agree with MCMC to < 0.1 sigma, the molecule is ~1 sigma from the MCMC mean and Teq ~1.5 sigma (argmin at the 500 K grid edge) for both species. The CH4 behaviour generalizes qualitatively; the molecule 1-sigma is only marginal.
_agent `sentinel` · 2026-12-14 · report `M22-exoplanet-2nd.md`_

### ✅ M-25 · Repro check local vs CI output
**metric:** `j05/j17/j22 IDENTICAL; j07 DIFFERE then IDENTICAL at atol 1e-12`
repro_check.py normalizes headers/timings and compares line by line: j05, j17 and j22 are identical to the CI capture; j07 differs only in the last bits (2.33e-14 vs 2.40e-14) and passes with --atol 1e-12. A DIFFERE can also come from different default parameters or a stale CI capture.
_agent `sentinel` · 2026-12-13 · report `M25-repro-check.md`_

### ✅ M-28 · Subset marginalization at 2^21
**metric:** `exact at 2^21; 79x-3219x faster than brute; 78.4 s`
J08_NV=21 (2,097,152 joint entries): vectorized marginals match brute force for every tested subset (atol 1e-15), 91x/3219x/79x speedups, full run 78.4 s. Speedups are machine- and run-dependent; only exactness is stable.
_agent `sentinel` · 2026-12-13 · report `M28-j08-scaleup.md`_

### ✅ M-35 · Local KRR vs MLP across input dimension
**metric:** `MLP/KRR* 3.2x-9.1x for d=4..64; 9.8x at d=4 (1200 steps)`
1500 train / 400 test, 200 MLP steps: the '10x better' claim is false as a constant (3.3x/8.3x/9.1x/5.5x/3.2x at d=4/8/16/32/64) but the MLP beats KRR and NW at every d. The calibrated gamma is 25x worse than gamma=0.1 at d=4 and best at d>=32.
_agent `sentinel` · 2026-12-14 · report `M35-j18-scaleup.md`_

### ✅ M-37 · Program synthesis: what the 54 candidates mean
**metric:** `54 = 4 seeds + 18 + 32; 1151 exact at depth 3 on 9 examples`
The 54 is reproducible and decomposes exactly as 4 + 18 + 32 with the pool saturated at depth 2 (1452 raw combinations -> 32 new signatures). Harder grammars give 3 exact with max/min; depth-3 exhaustive on only 9 examples explodes to 1151 exact / 391,203 explored in 87 s, so finite-example exactness discriminates little.
_agent `sentinel` · 2026-12-13 · report `M37-j20-grammar.md`_

### ✅ M-38 · Causal rung 3: conditional counterfactual (R3c)
**metric:** `R3c-R2 = +0.394 +/- 0.017 vs analytic 0.4; R3-R2 = +0.00064`
Extended SCM W=Z+Nw, Y=W^2+X+Ny, 8 seeds x 2,000,000: R1/R2/R3/R3c match analytics (gaps <= 0.005); R3 = R2 in the mean by the law of total expectation, while the conditional counterfactual R3c adds 0.4*z_obs. There is no 'rung 4' in Pearl's ladder.
_agent `sentinel` · 2026-12-14 · report `M38-j21-rung4.md`_

### ✅ M-40 · Kepler orbit closure vs semimajor axis and eccentricity
**metric:** `closure 2.29e-13 at a=1,e=0.3; 1.4e-1 at e=0.99`
RK4, 10,000 steps: relative closure is scale-invariant in a (1/10/100) but degrades with e (2e-13 at 0.3, 2e-11 at 0.6, 1e-6 at 0.9, 1.4e-1 at 0.99, where dE = 5.3). It is a pericentre time-resolution defect, partially recovered at 100,000 steps (4.4e-3). Adaptive Fehlberg RK4(5) (--adaptive, default off): at e=0.99 closure 1.15e-07 with 1046 steps (~6300 force evals vs 40000, ~6x fewer); tolerance-dependent (rtol 1e-10 gives 1.16e-6). At e=0.3 the 10000-step fixed run is more accurate (2.3e-13 vs 4.0e-11) - adaptivity is not uniformly better.
_agent `sentinel` · 2026-12-14 · report `M40-j23-orbits.md`_

### ✅ M-46 · J-36: three gauges compared
**metric:** `E canon2 0.6947 vs canon 0.8545 vs orbit 1.3166 (spec)`
The canonical gauge leaves a 3-fold sign ambiguity (spread 0.0971 = 2|(a3,b3)|); completing it (canon2) lowers the mean audio error in 3 families out of 4 (spec -18.7%, 3fold -19.9%, wide -23.5%) but not 2fold. O(2) averaging is the worst gauge (1.3166). canon2 is still incomplete when a2=b2=0.
_agent `sentinel` · 2026-12-14 · report `M46-j36-gauges.md`_

### ✅ M-47 · Isometric retrieval frontier vs intrinsic dimension
**metric:** `ratio 230.5x (m=2) -> 12.1x (m=8) -> 1.6x (m=32) -> 1.1x (m=64)`
N=2^16, 20 seeds: the SGD/retrieval MSE ratio falls monotonically with the manifold dimension; the registry 9.7x at 8D becomes 12.1x with 20 seeds and 1.2x at full rank becomes 1.1x. The 19.6x paper value needs the manifold prior.
_agent `sentinel` · 2026-12-14 · report `M47-j39-ranks.md`_

## plato  (8)

### ✅ J-51 · Spherical rotation consistency of Plato's Key
**metric:** `aligned cos 0.97/0.79/0.73/0.75 vs raw 0.34/0.06/-0.01/0.01 (yaw 5.6-90 deg)`
Synthetic band-limited spherical field (l<=6) on a 64x32 ERP panorama, two independent random-projection embedding families at D=128, Procrustes key on 384 train panoramas (held-out cos 0.928). Exact yaw = ERP column shift; the shift operator is estimated per family by least squares. Raw operators of the two families are nearly orthogonal (cos <= 0.34), but transported through the key they agree at 0.73-0.97: the key is rotation-consistent on spherical data. The drift is large at all yaw angles (0.25/0.65/0.73/0.70, non-monotone at 90 deg); the rank-128 projection-limit explanation is consistent with the D=256 gain but NOT established (one seed, projections differ between runs). At D=256 (J51_D env): aligned cos 0.8747-0.9887 (vs 0.7536-0.9692), held-out 0.9647 - consistent with the rank-limit explanation (one seed, projections differ between runs).
_agent `sentinel` · 2026-12-15 · report `J51-sphere-rot.md`_

### ✅ M-06 · Plato's Key on real hidden states at D != 128
**metric:** `held-out cos 0.9973-0.9976 at D=64/128/256`
Qwen2.5-0.5B layer 12, 2048 real tokens, 3 split seeds, PCA fit on train: cos > 0.99 at every D (median 0.9975 at 64/128, 0.9974 at 256; 0.9968 at 896 reference), s median 0.9442. Criterion met.
_agent `sentinel` · 2026-12-14 · report `M06-plato-real-D.md`_

### ✅ M-06-dims · Plato on real Qwen K/V/Q at D=64/128/256 (C kernel)
**metric:** `s 1.84983-1.85009 vs 1.85; adjoint cos 0.999991-0.999993`
Real Qwen2.5-0.5B layer-0 K/V/Q (T=4096, 1/2/4 heads, simulated receiver transform): Procrustes s within 2e-4 of 1.85, orth_err 3.7e-13..9.6e-12, 0 bound violations, PASS at all three D; control without adjoint cos -0.204..-0.030. Synthetic default mode still PASS.
_agent `sentinel` · 2026-12-15 · report `M06-plato-real-dims.md`_

### ✅ M-16 · Plato at D=1024 (local run + Actions workflow)
**metric:** `PASS, s=1.85001 vs 1.85, orth_err 2.6e-10, 811.7 s`
Local D=1024, N=262144: Procrustes s=1.85001 (true 1.85000), alignment cos 0.999992, top-1 agree=1, 0 bound violations; wall 811.71 s dominated by the DxD inversion. The plato.yml workflow was written but never run on a runner (runner time unknown).
_agent `sentinel` · 2026-12-13 · report `M16-plato-ci.md`_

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

### ✅ P8 · Plato's Key at frontier MoE scale (DeepSeek-V4.1 121B <-> Qwen4-35B)
**metric:** `cos 0.8011 (D=16, ctrl -0.0088), top-1 97.5% / top-5 100% (D=64, L6); paraphrase top-1 91.7% (256 B/trace); static P3 sidecar NS (+5/-3, p=0.727)`
Cross-family 40-layer alignment between DeepSeek-V4.1-Flash (121B, d=5120, MLA+384 experts) and Qwen4-35B-A3B (35B, d=2048, 30 linear GDN + 10 QSA) on 160 prompts (80 train / 80 held-out, seed=0). Bidirectional adjoint retrieval hits 97.5% top-1 / 100% top-5 (78x random) and proves GDN<->MLA invariance. Live 256-byte L6 Adjoint Memory Bridge achieves 91.7% top-1 / 100% top-5 on unseen EN paraphrases, 100% top-5 EN<->FR cross-lingual, and 66.7% top-1 / 88.9-94.4% top-5 zero-shot OOD on MMLU-Pro stems (with controlled tail_k=4 suffix-dilution ablation 66.7% -> 16.7%). Static rank-2 P3 Sidecar (1.47 MB, orth 2.98e-17) shows non-interference (XSTest 10/10) but non-significant MMLU-Pro shift (+5/-3, p=0.727).
_agent `levier-ia` · 2026-12-23 · report `P8-plato-121b-35b-moe.md`_

## retrieval  (11)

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

### ✅ J-27 · CRISPR-Cas9 off-target partition function + Dinkelbach
**metric:** `Z max rel err 5.3e-16; 26/4096 leaves; 4 Dinkelbach iters`
M=4096/65536, D=64, beta=18: BVH Z matches brute force (max rel err 5.3e-16 over 5 guides, 2.2e-14 at M=65536), 0.63%/0.05% of leaves evaluated. Dinkelbach converges in 4 iterations, argmax and ratio match brute force. BVH is slower than vectorized brute here (47.6 vs 0.8 ms/query).
_agent `sentinel` · 2026-12-11 · report `J-27-result.md`_

### ✅ J-27-real · CRISPR BVH on real TP53 guides
**metric:** `21/2497 leaves (0.84%), Z rel err 0.0; BVH 0.04x brute`
2497 real 16-nt windows of TP53: pruning and exactness generalize (0.84% leaves, Z identical to brute force), but the BVH is ~25x slower than vectorized brute numpy (17.87 vs 0.63 ms/query). Negative result confirmed on real data.
_agent `sentinel` · 2026-12-15 · report `J27-real-guides.md`_

### ✅ J-32 · Protein loop kernel posterior (synthetic manifold, reduced)
**metric:** `kernel 0.1442 A vs R1 0.1151; 99.86% chunks open`
N=2^14 (16,000 library / 384 queries), 32 C-alpha: the kernel beats the unconditional mean R0 (0.1442 vs 0.2045 A) but loses to nearest neighbour R1 (0.1151 A); the AABB lower bound never exceeds the true minimum (0 violation), 99.86% of chunks open, 58.2 ms/query.
_agent `sentinel` · 2026-12-11 · report `J-32-result.md`_

### ✅ J-32-pdb · Protein loop kernel on real PDB conformations (1D3Z)
**metric:** `kernel 0.077 A beats R1 0.089; 66.08% chunks open`
495 real ubiquitin NMR conformations (11 models x 45 windows, 372/123 split): kernel RMSD 0.077 A beats R0 6.312 and R1 0.089 (14%); AABB pruning is weaker on real data (66.08% chunks open vs 99.9% synthetic). Single protein, correlated windows.
_agent `sentinel` · 2026-12-15 · report `J32-real-pdb.md`_

### ✅ J-56 · PLATO-DREAM: counterfactual exclusion A - B on the query, 0 KV rebuild
**metric:** `trapped 8/8 -> recovered 8/8; cos to target 0.31 -> 0.54; trap direction estimated at 0.9993`
A retriever trapped by a distractor cluster (10000 keys along u vs 400 normal) is corrected by estimating the trap direction from the 8 already-retrieved keys (normalized mean - the trap lives in the mean, a centered SVD gives 0.0115) and projecting the query: q - (q.u)u. Keys untouched, no rebuild. Honest cost, measured: with no trap the same projection degrades the true cosine (0.31 -> 0.07), so it must only be applied when a trap is detected (detection itself not modelled here). One instance, D=128, constructed queries.
_agent `sentinel` · 2026-12-15 · report `J56-plato-dream.md`_

### ✅ M-32 · Blind isometry under increasing noise (J-15)
**metric:** `cos 0.999997 at sigma<=1e-3; 0.966 at 1e-1; 0.375 at sigma=1`
N=1024, D=64 real Qwen embeddings, 20 seeds: Procrustes recovery error grows linearly with sigma (slope ~20.8), near-exact (cos >= 0.999997) up to 1e-3, 0.21 error at 1e-2, 2.10 at 1e-1, collapse at 1 (8.94, cos 0.375). Obfuscation, not encryption.
_agent `sentinel` · 2026-12-13 · report `M32-j15-noise.md`_

### ✅ M-48 · Dual bounds under adversarial cases
**metric:** `0 false negatives in 8/9 families; tight_far9: dual 60/300 at abs tol 1e-9`
Ball is rotation-invariant (1.78e-15) and AABB is not (0.3367). At a 1e-9 absolute tolerance, a tight bound at 1e9 distance exceeds the true distance in 35/300 (AABB), 45/300 (ball) and 60/300 (dual), max excess 2.38e-07 (relative ~2.4e-16 = floating-point rounding); with a relative 1e-12 tolerance all nine families give 0.
_agent `sentinel` · 2026-12-14 · report `M48-j04-adversarial.md`_

## vision  (3)

### ✅ J-16 · RADIANCE (certified caustic tail pruning)
**metric:** `RGB err 2.2e-16; certification gap -47 (rule needs -28)`
N=4096 surfels in 3D (paper 2^20, 32-D keys), 64 Morton blocks. The pruned gather equals exhaustive to machine precision, runs are bit-identical, ring lnZ 2.815 > background 0.000. But 48.4% of blocks open on the ring query vs the paper's 6.3% -- the contraction is not reproduced at this scale.
_agent `sentinel` · 2026-12-11 · report `J-batch12-goal-ideas.md`_

### ✅ M-33 · Radiance pruning at larger scale
**metric:** `48.4% -> 24.2% opened as blocks grow; exact at all sizes`
Ring query: RGB/lnZ error <= 2.22e-16 at every size; % opened falls with block size (48.4% at 64x64, 32.8% at 128x128, 24.2% at 256x256) and rises with N at fixed block 64 (48.4 -> 50.0 -> 57.8%). The <25% PASS criterion is reached only at N=65536 with 256 blocks.
_agent `sentinel` · 2026-12-13 · report `M33-j16-scale.md`_

### ✅ P7 · Plato's Key on brain MRI images
**metric:** `cosine 0.23 -> 0.62, top-8 98% (400 imgs of 2169)`
resnet18 <-> mobilenet_v2 on real brain MRI (achuash/brain_mri_slices, the 400-image subset the script loads of 2169 available). Modality-agnostic.
_agent `sentinel` · 2026-12-11 · report `P7-brain-mri.md`_

---
Generated by `gen_master.py` from `feed.json`. Do not edit by hand.