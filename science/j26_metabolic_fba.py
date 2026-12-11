#!/usr/bin/env python
"""J-26 reduced-scale reproduction of XENO-METABOLIC-FBA (numpy + stdlib only).

Reduced scale (paper in parentheses):
  6 metabolites x 10 reactions, rank(S) = 4  (paper: 32 reactions)
  N = 100_000 sampled steady-state modes in 3_125 boxes of 32  (paper: 2^20)
  20 random draws                            (paper: one network)

The paper's sampler is not released; the spec lets us choose one, so the main
ensemble is convex combinations of the extreme rays of
P = {v >= 0, S v = 0, sum(v) = 1} with Dirichlet(1) weights (= normalised
exponentials).  That sampler lives in the relative interior, so a second,
sparser ensemble (each weight kept with probability SPARSE_P) is run only as a
diagnostic: it is the only way the knockout face v_r = 0 is ever touched.

Metrics per draw:
  (a) Dinkelbach fractional yield over the samples vs brute force.
  (b) knockout pruning certificate (outward-rounded box lower bound) vs a
      brute-force check of every pruned box.
  (c) exact fractional optimum over the polytope's vertices (Dinkelbach over
      the vertex set, brute-forced) vs the sample optimum -> sampling error.
"""

import itertools
import time

import numpy as np

M, R, RANK = 6, 10, 4          # metabolites, reactions, rank(S)
N, BOX = 100_000, 32           # ensemble size, box size
NBOX = N // BOX               # 3_125
DRAWS = 20
SEED = 20261211
CHUNK = 4096                  # samples generated per chunk
SPARSE_P = 0.02               # weight kept, sparse diagnostic ensemble
TOL = 1e-12


def make_problem(rng):
    """Random rank-4 S (6x10) with rank([S;1]) = 5, positive cost vectors, knockout r."""
    while True:
        S = rng.standard_normal((M, RANK)) @ rng.standard_normal((RANK, R))
        if np.linalg.matrix_rank(S) != RANK:
            continue
        if np.linalg.matrix_rank(np.vstack([S, np.ones(R)])) != RANK + 1:
            continue
        return (S,
                rng.uniform(0.5, 1.5, R),
                rng.uniform(0.5, 1.5, R),
                int(rng.integers(R)))


def enumerate_vertices(S):
    """Exact vertices of {v >= 0, S v = 0, sum(v) = 1}.

    A vertex needs R - rank([S;1]) = 5 zeros.  (The spec says 4-subset /
    C(10,4); with rank(S) = 4 that system is rectangular and unsolvable, so the
    correct active-set size is 5 and the bound is C(10,5) = 252.)
    """
    basis = np.linalg.svd(S)[2][:RANK]        # orthonormal row-space basis
    nz = R - (RANK + 1)                      # zeros per vertex
    seen, out = set(), []
    for Z in itertools.combinations(range(R), nz):
        free = [j for j in range(R) if j not in Z]
        A = np.vstack([basis[:, free], np.ones((1, nz))])
        b = np.concatenate([np.zeros(RANK), [1.0]])
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        if sol.min() < -TOL:
            continue
        v = np.zeros(R)
        v[free] = np.maximum(sol, 0.0)
        v /= v.sum()
        key = tuple(np.round(v, 12))
        if key not in seen:
            seen.add(key)
            out.append(v)
    return np.array(out)


def sample_ensemble(rays, rng, sparse=False):
    """N convex combinations of rays, boxed as (NBOX, BOX, R)."""
    K = len(rays)
    V = np.empty((N, R))
    for s in range(0, N, CHUNK):
        m = min(CHUNK, N - s)
        Z = -np.log(rng.random((m, K)))            # Exp(1) -> Dirichlet(1) weights
        if sparse:
            best = np.argmax(Z, axis=1)
            Z = Z * (rng.random((m, K)) < SPARSE_P)
            empty = Z.sum(axis=1) == 0
            Z[empty, best[empty]] = 1.0            # never drop every ray
        V[s:s + m] = (Z / Z.sum(axis=1, keepdims=True)) @ rays
    return V.reshape(NBOX, BOX, R)


def dinkelbach(prod, atp, max_pass=1000):
    """Dinkelbach from lambda = 0 over a finite set. Returns (lambda, index, passes)."""
    lam, prev, passes = 0.0, -1, 0
    while True:
        passes += 1
        idx = int(np.argmax(prod - lam * atp))
        new_lam = float(prod[idx] / atp[idx])
        if idx == prev or passes >= max_pass:      # argmax repeated => lam is fixed
            return new_lam, idx, passes
        prev, lam = idx, new_lam


def pruning_stats(Vb, r):
    """Boxes pruned by L[r] = nextafter(min v_r, -inf) > 0, and false prunes."""
    prune = np.nextafter(Vb[:, :, r].min(axis=1), -np.inf) > 0.0
    npru = int(prune.sum())
    false = int((~(Vb[prune][:, :, r] > 0.0).all(axis=1)).sum()) if npru else 0
    return npru, false


def fmt(x):
    return "n/a" if x is None else f"{x:.6f}"


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    rec = []

    for d in range(DRAWS):
        # A random rank-4 S often misses the positive orthant (the 6-dim
        # nullspace meets R^10_+ with probability 382/512 by Cover's formula),
        # which would leave P empty; resample until P is nonempty.
        while True:
            S, cp, ca, r = make_problem(rng)
            verts = enumerate_vertices(S)
            if len(verts):
                break
        K = len(verts)
        assert np.max(np.abs(S @ verts.T)) < 1e-9 and np.all(verts >= 0.0)
        assert np.allclose(verts.sum(axis=1), 1.0)

        # (c) exact polytope optima, Dinkelbach over the vertices, brute-forced
        vp, va = verts @ cp, verts @ ca
        lp_all = float((vp / va).max())
        lam_v, _, _ = dinkelbach(vp, va)
        assert abs(lam_v - lp_all) <= 1e-12 * lp_all
        in_face = verts[:, r] <= TOL
        lp_ko = float((vp[in_face] / va[in_face]).max()) if in_face.any() else None
        if in_face.any():
            lam_k, _, _ = dinkelbach(vp[in_face], va[in_face])
            assert abs(lam_k - lp_ko) <= 1e-12 * lp_ko

        # (a)(b) continuous ensemble, exactly as specified
        Vf = sample_ensemble(verts, rng)
        assert np.all(Vf >= 0.0) and np.allclose(Vf.sum(axis=2), 1.0)
        assert np.max(np.abs(Vf.reshape(N, R) @ S.T)) < 1e-9   # steady state
        Pf, Af = Vf @ cp, Vf @ ca
        pf, af = Pf.ravel(), Af.ravel()
        lam, idx, passes = dinkelbach(pf, af)
        ratios = pf / af
        bf_idx = int(np.argmax(ratios))
        bf_lam = float(ratios[bf_idx])
        maxprod = float(ratios[int(np.argmax(pf))])
        npr, fp = pruning_stats(Vf, r)
        ko_f = Vf[:, :, r] == 0.0
        ko_sample = float((Pf[ko_f] / Af[ko_f]).max()) if ko_f.any() else None

        # sparse diagnostic: exercises the knockout face
        Vs = sample_ensemble(verts, rng, sparse=True)
        Ps, As = Vs @ cp, Vs @ ca
        npr_s, fp_s = pruning_stats(Vs, r)
        ko_s_mask = Vs[:, :, r] == 0.0
        ko_sample_s = float((Ps[ko_s_mask] / As[ko_s_mask]).max()) if ko_s_mask.any() else None
        gap_ko_s = (lp_ko - ko_sample_s) if (lp_ko is not None and ko_sample_s is not None) else None

        rec.append(dict(
            K=K, lam=lam, bf_lam=bf_lam, idx=idx, bf_idx=bf_idx, passes=passes,
            maxprod=maxprod, npr=npr, fp=fp, lp_all=lp_all, lp_ko=lp_ko,
            ko_sample=ko_sample, npr_s=npr_s, fp_s=fp_s,
            ko_sample_s=ko_sample_s, gap_ko_s=gap_ko_s, ko_n_s=int(ko_s_mask.sum()),
        ))
        print(f"draw {d:02d}: K={K:3d} | Dinkelbach lam={lam:.6f} passes={passes} "
              f"idx_ok={int(idx == bf_idx)} lam_ok={int(abs(lam - bf_lam) <= 1e-12 * bf_lam)} | "
              f"maxprod={maxprod:.6f} lift={lam / maxprod - 1:+.1%} | "
              f"prune {npr}/{NBOX} fp={fp} | "
              f"LP={lp_all:.6f} sample={bf_lam:.6f} gap={lp_all - bf_lam:.6f} | "
              f"ko: LP={fmt(lp_ko)} sample={fmt(ko_sample)} | "
              f"sparse: prune {npr_s}/{NBOX} fp={fp_s} ko_n={int(ko_s_mask.sum())} "
              f"ko_sample={fmt(ko_sample_s)} ko_gap={fmt(gap_ko_s)}")

    # ---- summary -----------------------------------------------------------
    ks = np.array([x["K"] for x in rec])
    passes = np.array([x["passes"] for x in rec])
    lifts = np.array([x["lam"] / x["maxprod"] - 1 for x in rec])
    gaps = np.array([x["lp_all"] - x["bf_lam"] for x in rec])
    pr_f = np.array([x["npr"] / NBOX for x in rec])
    pr_s = np.array([x["npr_s"] / NBOX for x in rec])
    gap_ko = np.array([x["gap_ko_s"] for x in rec if x["gap_ko_s"] is not None])
    lam_ok = sum(abs(x["lam"] - x["bf_lam"]) <= 1e-12 * x["bf_lam"] for x in rec)
    idx_ok = sum(x["idx"] == x["bf_idx"] for x in rec)
    fp_tot = sum(x["fp"] for x in rec) + sum(x["fp_s"] for x in rec)
    ko_f_def = sum(x["ko_sample"] is not None for x in rec)
    ko_s_def = sum(x["ko_sample_s"] is not None for x in rec)

    print("\nSUMMARY (reduced scale: N=100_000, 10 reactions, 20 draws)")
    print(f"rays K: min={ks.min()} median={int(np.median(ks))} max={ks.max()} (bound C(10,5)=252)")
    print(f"(a) Dinkelbach exact lambda match {lam_ok}/20, argmax index match {idx_ok}/20")
    print(f"    Q-evaluations (passes): {list(map(int, passes))}; <=3: {int((passes <= 3).sum())}/20")
    print(f"    lift over max-product corner: mean {lifts.mean():+.1%} "
          f"(min {lifts.min():+.1%}, max {lifts.max():+.1%})")
    print(f"(b) continuous ensemble prune fraction: mean {pr_f.mean():.1%} "
          f"(min {pr_f.min():.1%}, max {pr_f.max():.1%}); false prunes {sum(x['fp'] for x in rec)}")
    print(f"    sparse diagnostic prune fraction: mean {pr_s.mean():.1%} "
          f"(min {pr_s.min():.1%}, max {pr_s.max():.1%}); false prunes {sum(x['fp_s'] for x in rec)}")
    print(f"(c) polytope-vs-sample gap (unconstrained): mean {gaps.mean():.6f} "
          f"median {np.median(gaps):.6f} max {gaps.max():.6f}; all >= 0: {bool(np.all(gaps >= -1e-12))}")
    print(f"    knockout sample optimum defined: continuous {ko_f_def}/20, sparse {ko_s_def}/20")
    if len(gap_ko):
        print(f"    knockout gap (sparse, LP - sample): mean {gap_ko.mean():.6f} max {gap_ko.max():.6f}")
    print(f"total false prunes (all draws, both ensembles): {fp_tot}")
    print(f"runtime {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
