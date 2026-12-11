# J-26 result: XENO-METABOLIC-FBA, reduced-scale CPU experiment

Script: `top10/j26_metabolic_fba.py` (numpy + stdlib only).
Command: `python top10\j26_metabolic_fba.py` (Python 3.10.4, Windows, seed 20261211, fully deterministic).
Spec: `docs/goal/J-26-spec.md` §3. Paper: `pdf/XENO-METABOLIC-FBA.pdf` (not consulted beyond the spec; its sampler, code and hardware are not released).

## Scale

| quantity            | paper (spec §2)   | this run                         |
|---------------------|-------------------|----------------------------------|
| reactions           | 32                | 10                               |
| metabolites         | -                 | 6 (rank S = 4, rank [S;1] = 5)    |
| ensemble N          | 2^20 = 1,048,576  | 100,000 = 3,125 boxes x 32        |
| networks / draws    | 1 (not released)  | 20 random synthetic draws        |
| vertices K          | -                 | 6..36 (median 21)                |

## Deviations from the spec (all forced by the spec's own arithmetic, all documented in code)

1. **Vertex active-set size.** The spec says "4-subset Z ... solve [S_free; 1] v_free = [0..0; 1] ... (<= C(10,4) = 210)". With rank(S) = 4 and rank([S;1]) = 5, a vertex of `{v>=0, Sv=0, sum(v)=1}` needs **5** zeros: `[S_free;1]` with a 4-subset is 5x6 (or 7x6 without reducing S) and `numpy.linalg.solve` rejects it. The code uses 5-subsets with a rank-4 row-space basis of S, so the correct bound is C(10,5) = 252. (C(10,4) and C(10,6) are both 210, which is likely where the 210 came from.) All enumerated vertices were asserted feasible: `S v = 0`, `v >= 0`, `sum(v) = 1`.
2. **Empty polytopes.** A random rank-4 S often leaves `P` empty (first unpatched run: draw 00 had K = 10, draw 01 had K = 0). The code resamples S until P is nonempty; results are conditional on that.
3. **Sampler + diagnostic.** The spec says the sampler is our choice. Main ensemble: convex combinations of the extreme rays with Dirichlet(1) weights (normalised exponentials). This lives in the relative interior, so it never satisfies `v_r = 0`; a second **sparse diagnostic** ensemble (each weight kept with p = 0.02) is run in the same draws to actually exercise the knockout face. It is an addition, not a spec metric.

## Raw output (verbatim)

```
draw 00: K= 10 | Dinkelbach lam=0.958793 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.936945 lift=+2.3% | prune 3125/3125 fp=0 | LP=0.984163 sample=0.958793 gap=0.025370 | ko: LP=n/a sample=n/a | sparse: prune 3125/3125 fp=0 ko_n=0 ko_sample=n/a ko_gap=n/a
draw 01: K= 26 | Dinkelbach lam=1.031278 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.994714 lift=+3.7% | prune 3125/3125 fp=0 | LP=1.278922 sample=1.031278 gap=0.247644 | ko: LP=1.278922 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=59201 ko_sample=1.278922 ko_gap=0.000000
draw 02: K=  6 | Dinkelbach lam=1.200680 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.167786 lift=+2.8% | prune 3125/3125 fp=0 | LP=1.202158 sample=1.200680 gap=0.001479 | ko: LP=1.202158 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=83170 ko_sample=1.202158 ko_gap=0.000000
draw 03: K= 14 | Dinkelbach lam=1.242154 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.155337 lift=+7.5% | prune 3125/3125 fp=0 | LP=1.285431 sample=1.242154 gap=0.043277 | ko: LP=1.285431 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=34979 ko_sample=1.285431 ko_gap=0.000000
draw 04: K= 34 | Dinkelbach lam=1.158476 passes=2 idx_ok=1 lam_ok=1 | maxprod=1.158476 lift=+0.0% | prune 3125/3125 fp=0 | LP=1.411044 sample=1.158476 gap=0.252569 | ko: LP=1.411044 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=40005 ko_sample=1.411044 ko_gap=0.000000
draw 05: K= 24 | Dinkelbach lam=0.791703 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.775758 lift=+2.1% | prune 3125/3125 fp=0 | LP=0.832114 sample=0.791703 gap=0.040412 | ko: LP=0.816726 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=64129 ko_sample=0.816726 ko_gap=0.000000
draw 06: K=  6 | Dinkelbach lam=1.012367 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.989062 lift=+2.4% | prune 3125/3125 fp=0 | LP=1.015336 sample=1.012367 gap=0.002970 | ko: LP=1.015336 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=83558 ko_sample=1.015336 ko_gap=0.000000
draw 07: K= 16 | Dinkelbach lam=1.080692 passes=2 idx_ok=1 lam_ok=1 | maxprod=1.080692 lift=+0.0% | prune 3125/3125 fp=0 | LP=1.152870 sample=1.080692 gap=0.072177 | ko: LP=1.139785 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=74141 ko_sample=1.139785 ko_gap=0.000000
draw 08: K= 10 | Dinkelbach lam=1.013698 passes=2 idx_ok=1 lam_ok=1 | maxprod=1.013698 lift=+0.0% | prune 3125/3125 fp=0 | LP=1.033064 sample=1.013698 gap=0.019366 | ko: LP=1.009933 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=79587 ko_sample=1.009933 ko_gap=0.000000
draw 09: K= 30 | Dinkelbach lam=1.020259 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.004283 lift=+1.6% | prune 3125/3125 fp=0 | LP=1.341445 sample=1.020259 gap=0.321185 | ko: LP=1.341445 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=50103 ko_sample=1.341445 ko_gap=0.000000
draw 10: K= 18 | Dinkelbach lam=1.224394 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.160161 lift=+5.5% | prune 3125/3125 fp=0 | LP=1.320164 sample=1.224394 gap=0.095770 | ko: LP=1.307114 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=65215 ko_sample=1.307114 ko_gap=0.000000
draw 11: K= 20 | Dinkelbach lam=1.205674 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.182799 lift=+1.9% | prune 3125/3125 fp=0 | LP=1.256559 sample=1.205674 gap=0.050885 | ko: LP=1.256559 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=58335 ko_sample=1.256559 ko_gap=0.000000
draw 12: K= 22 | Dinkelbach lam=1.291122 passes=2 idx_ok=1 lam_ok=1 | maxprod=1.291122 lift=+0.0% | prune 3125/3125 fp=0 | LP=1.407442 sample=1.291122 gap=0.116320 | ko: LP=1.407442 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=70948 ko_sample=1.407442 ko_gap=0.000000
draw 13: K= 12 | Dinkelbach lam=0.943777 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.898005 lift=+5.1% | prune 3125/3125 fp=0 | LP=0.990032 sample=0.943777 gap=0.046256 | ko: LP=0.990032 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=74332 ko_sample=0.990032 ko_gap=0.000000
draw 14: K= 36 | Dinkelbach lam=1.387432 passes=4 idx_ok=1 lam_ok=1 | maxprod=1.299365 lift=+6.8% | prune 3125/3125 fp=0 | LP=1.626664 sample=1.387432 gap=0.239232 | ko: LP=1.626664 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=45426 ko_sample=1.626664 ko_gap=0.000000
draw 15: K= 34 | Dinkelbach lam=1.138212 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.092724 lift=+4.2% | prune 3125/3125 fp=0 | LP=1.493467 sample=1.138212 gap=0.355255 | ko: LP=1.480799 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=57488 ko_sample=1.480799 ko_gap=0.000000
draw 16: K= 28 | Dinkelbach lam=1.327301 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.272879 lift=+4.3% | prune 3125/3125 fp=0 | LP=1.603025 sample=1.327301 gap=0.275724 | ko: LP=1.122518 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=26174 ko_sample=1.122518 ko_gap=0.000000
draw 17: K= 22 | Dinkelbach lam=1.092451 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.049682 lift=+4.1% | prune 3125/3125 fp=0 | LP=1.340701 sample=1.092451 gap=0.248250 | ko: LP=1.340701 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=66588 ko_sample=1.340701 ko_gap=0.000000
draw 18: K= 20 | Dinkelbach lam=0.975934 passes=3 idx_ok=1 lam_ok=1 | maxprod=0.974411 lift=+0.2% | prune 3125/3125 fp=0 | LP=1.135325 sample=0.975934 gap=0.159391 | ko: LP=0.907860 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=38482 ko_sample=0.907860 ko_gap=0.000000
draw 19: K= 24 | Dinkelbach lam=1.173937 passes=3 idx_ok=1 lam_ok=1 | maxprod=1.113648 lift=+5.4% | prune 3125/3125 fp=0 | LP=1.338321 sample=1.173937 gap=0.164383 | ko: LP=1.172336 sample=n/a | sparse: prune 0/3125 fp=0 ko_n=64303 ko_sample=1.172336 ko_gap=0.000000

SUMMARY (reduced scale: N=100_000, 10 reactions, 20 draws)
rays K: min=6 median=21 max=36 (bound C(10,5)=252)
(a) Dinkelbach exact lambda match 20/20, argmax index match 20/20
    Q-evaluations (passes): [3, 3, 3, 3, 2, 3, 3, 2, 2, 3, 3, 3, 2, 3, 4, 3, 3, 3, 3, 3]; <=3: 19/20
    lift over max-product corner: mean +3.0% (min +0.0%, max +7.5%)
(b) continuous ensemble prune fraction: mean 100.0% (min 100.0%, max 100.0%); false prunes 0
    sparse diagnostic prune fraction: mean 5.0% (min 0.0%, max 100.0%); false prunes 0
(c) polytope-vs-sample gap (unconstrained): mean 0.138896 median 0.106045 max 0.355255; all >= 0: True
    knockout sample optimum defined: continuous 0/20, sparse 19/20
    knockout gap (sparse, LP - sample): mean 0.000000 max 0.000000
total false prunes (all draws, both ensembles): 0
runtime 54.6 s
```

`passes` counts full `Q(lambda)` evaluations; the last pass only confirms the repeated argmax, so the number of lambda updates is `passes - 1` = 1..3 in every draw.

## Verdict per claim

| # | claim (spec §1-2) | verdict |
|---|---|---|
| 1 | Dinkelbach over a finite set converges to the exact max ratio | **reproduced**: 20/20 exact lambda and 20/20 argmax index match against brute force |
| 2 | "converges in 1-3 iterations" | **partially**: lambda updates are 1..3 in 20/20 draws; full Q-evaluations are 2..4 and <=3 in 19/20 (draw 14 needs 4) |
| 3 | box pruning certificate for knockout (outward-rounded lower bound, no false prunes) | **reproduced for soundness**: 0 false prunes over 20 draws x 2 ensembles x 3,125 boxes, each pruned box brute-forced. **Selectivity untested**: the continuous ensemble prunes 100% of boxes in every draw (no sampled mode lies on `v_r = 0`), and the sparse diagnostic prunes either 0% or 100% (boxes are all-or-nothing) |
| 4 | max-product corner 4.786/5.007 = 0.96 vs Dinkelbach 2.262/1.465 = 1.544, "+60%" | **not reproduced** (the numbers): different network, ensemble and scale, and the paper's ensemble is unreleased. The direction is consistent: Dinkelbach >= max-product corner in 20/20, strictly greater in 16/20, mean lift +3.0% (0.0%..+7.5%). The paper's +60% is itself a rounding artefact per spec §5 (+61.5% exact) |
| 5 | knockout rxn 0.3, compensatory "rxn 4.7" flux 0.792, 0.12 ms | **not tested**: no such reaction index exists among 32 reactions; the claim is internally inconsistent (spec §5) |
| 6 | 0.88 ms, zero index rebuild, zero DRAM cost | **not tested**: no hardware, solver or code given. This pure-numpy run takes 54.6 s for 20 draws, which says nothing about the paper's millisecond claims |
| 7 | Figure 1: flat 60.0% in every bin, latencies 0.12/0.88 ms | **not tested**: no figure data; the flat 60.0% cannot be a measurement (spec §5) |
| 8 | "certified branch-and-bound over a sampled ensemble, not an LP over the full polytope" | **confirmed as a limitation**: the sample optimum is strictly below the exact polytope optimum in 20/20 draws, gap mean 0.1389, median 0.1060, max 0.3553 (draw 15: LP 1.4935 vs sample 1.1382). Certification is over the samples, not the polytope |
| 9 | classical single-objective FBA on 1000+ reactions left to Simplex/LP | **not tested**: no 1000+ reaction network here |
| 10 | "-fsanitize=address,undefined clean" | **not tested**: Python/numpy, no C++ code |

Additional measured points:
- The knockout sample optimum is **undefined in 20/20 continuous draws** (no sampled mode has `v_r = 0`); the sample-side knockout gap is therefore unbounded there. In the sparse diagnostic it is defined 19/20 and the gap is exactly 0 because the sparse sampler can return a single ray (an exact vertex), so it recovers the LP optimum exactly whenever that vertex is drawn. That zero gap is a property of the diagnostic sampler, not evidence about the method.
- Dinkelbach lift over the max-product corner was 0.0% in draws 04, 07, 08, 12 (the max-product sample was already optimal there).

## What was NOT tested

- The paper's actual network (32 reactions), its 2^20 ensemble, its sampler, and all of its quoted optima (4.786/5.007, 2.262/1.465).
- Latencies (0.88 ms, 0.12 ms), "zero index rebuild", "zero DRAM cost", BVH layout, the "rxn 4.7 / 0.792" knockout, the sanitizer claim, Figure 1.
- The 1000+ reaction Simplex/LP scope claim.
- Real metabolic semantics: S is random synthetic; no biological network is modelled.

## Caveats and residual risk

- The sampler is our choice, and the sample-vs-polytope gap depends heavily on it: the interior Dirichlet sampler misses the optimum by up to 0.355, while a vertex-hitting sampler can hit it exactly. Any conclusion about "sampling error" is conditional on the sampler.
- The pruning test is structurally weak at this scale: with 32 samples per box and a knockout-feasible fraction far from 0/1, boxes are all-or-nothing, so the certificate's ability to separate prunable from non-prunable boxes is not exercised. Soundness (0 false prunes) is verified but cheap.
- The polytope experiment is conditional on `P` being nonempty (resampled).
- The vertex-enumeration reference is validated by feasibility asserts (`S v = 0`, `v >= 0`, `sum v = 1`) and by the completeness argument that every vertex has >= 5 zeros and rank([S;1]) = 5; it was not cross-checked against an independent LP solver.
- Everything here is deterministic (seed 20261211); a rerun reproduces the same numbers.
