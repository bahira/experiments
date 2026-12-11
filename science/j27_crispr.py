"""J-27 reduced-scale experiment (numpy + stdlib only).

CRISPR-Cas9 off-target partition function + single-SNP Dinkelbach, following
docs/goal/J-27-spec.md section 3.  Synthetic data, reduced scale.

Reduced scale (explicit): the paper uses N = 2^20 loci at 64D; here M = 4096
(and 65536) loci of 16 nt, 64D one-hot encoding, beta = 18.0 as in the paper.
w_p = 1 + 0.5*p/15 is INVENTED (the paper gives no w_p).  Every reported number
is measured by this script; nothing is assumed.
"""
import math
import time
import numpy as np

L, NB, D = 16, 4, 64
BETA = 18.0
# PAM is at the 3' end, so weight grows with position p (PAM-proximal heavier).
W = 1.0 + 0.5 * np.arange(L) / (L - 1)
PRUNE = 1e-16


# ---------------------------------------------------------------- encoding
def encode(seqs):
    """One-hot (4 bases x 16 positions) weighted by w_p -> 64D per locus."""
    one = np.asarray(seqs).ndim == 1
    seqs = np.atleast_2d(seqs)
    n = seqs.shape[0]
    K = np.zeros((n, D))
    rows = np.arange(n)
    for p in range(L):
        K[rows, p * NB + seqs[:, p]] = W[p]
    return K[0] if one else K


# ---------------------------------------------------------------- brute force
def brute_partition(K, q):
    """Z = sum_t exp(beta * K_t . q), max-shifted for float64 stability."""
    e = BETA * (K @ q)
    m = e.max()
    return float(np.exp(e - m).sum() * np.exp(m)), float(m + np.log(np.exp(e - m).sum()))


def brute_argmax(K, c):
    v = K @ c
    t = int(np.argmax(v))
    return t, float(v[t])


# ---------------------------------------------------------------- dual BVH
class BVH:
    """Binary tree over loci; each node stores the per-dimension max of K."""

    def __init__(self, K):
        self.K = K
        self.M = K.shape[0]
        size = 1
        while size < self.M:
            size *= 2
        self.size = size
        self.maxk = np.zeros((2 * size, D))          # padding stays 0 (K >= 0)
        self.maxk[size:size + self.M] = K
        for node in range(size - 1, 0, -1):
            np.maximum(self.maxk[2 * node], self.maxk[2 * node + 1],
                       out=self.maxk[node])

    def partition(self, q):
        """Exact-pruned Z; returns (Z, leaves_evaluated, nodes_visited)."""
        b = self.maxk @ q                            # node bound = sum_d q_d max_d
        stack = [1]
        leaves = nodes = 0
        rmax = -math.inf
        S = 0.0
        while stack:
            node = stack.pop()
            nodes += 1
            if rmax != -math.inf and math.exp(BETA * (float(b[node]) - rmax)) < PRUNE:
                continue                             # total contribution < float64 res
            if node >= self.size:
                idx = node - self.size
                if idx >= self.M:
                    continue
                s = float(self.K[idx] @ q)
                leaves += 1
                if rmax == -math.inf:
                    rmax, S = s, 1.0
                elif s > rmax:
                    S = S * math.exp(BETA * (rmax - s)) + 1.0
                    rmax = s
                else:
                    S += math.exp(BETA * (s - rmax))
            else:
                l, r = 2 * node, 2 * node + 1
                if b[l] >= b[r]:                     # pop the tighter child first
                    stack.append(r)
                    stack.append(l)
                else:
                    stack.append(l)
                    stack.append(r)
        return float(S * math.exp(BETA * rmax)), leaves, nodes

    def argmax(self, c):
        """argmax_t <c, K_t>; valid bound sum_d max(c_d,0) max_d (K >= 0)."""
        b = self.maxk @ np.maximum(c, 0.0)
        best, bestidx = -np.inf, -1
        stack = [1]
        while stack:
            node = stack.pop()
            if b[node] <= best:
                continue
            if node >= self.size:
                idx = node - self.size
                if idx >= self.M:
                    continue
                v = float(self.K[idx] @ c)
                if v > best:
                    best, bestidx = v, idx
            else:
                l, r = 2 * node, 2 * node + 1
                if b[l] >= b[r]:
                    stack.append(r)
                    stack.append(l)
                else:
                    stack.append(l)
                    stack.append(r)
        return bestidx, best


# ---------------------------------------------------------------- self-check
def check_bound(bvh, q, rng, trials=200):
    """Verify every sampled node bound >= max leaf score under it (q >= 0)."""
    b = bvh.maxk @ q
    worst = np.inf
    for _ in range(trials):
        node = int(rng.integers(1, bvh.size))
        lo = hi = node
        while lo < bvh.size:
            lo *= 2
        while hi < bvh.size:
            hi = 2 * hi + 1
        lo -= bvh.size
        hi = min(hi - bvh.size, bvh.M - 1)
        if lo > hi:
            continue
        worst = min(worst, b[node] - float((bvh.K[lo:hi + 1] @ q).max()))
    return worst


def make_guide(seqs, t0, nsub, rng):
    g = seqs[t0].copy()
    for p in rng.choice(L, size=nsub, replace=False):
        g[p] = (g[p] + rng.integers(1, NB)) % NB
    return g


def timed_partition(bvh, q, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        z, leaves, nodes = bvh.partition(q)
        ts.append((time.perf_counter() - t) * 1e3)
    return z, leaves, nodes, float(np.median(ts))


# ---------------------------------------------------------------- main
def main():
    print("J-27 reduced-scale experiment -- synthetic, numpy only")
    print(f"beta={BETA}  L={L}  D={D}  w_p=1+0.5*p/{L-1} (invented)  prune<{PRUNE:g}")
    print()

    # ---- setup M = 4096 -------------------------------------------------
    M = 4096
    rng = np.random.default_rng(0)
    seqs = rng.integers(0, NB, size=(M, L))
    K = encode(seqs)
    g_rng = np.random.default_rng(1)
    g = make_guide(seqs, 2000, 3, g_rng)
    Q = encode(g)
    bvh = BVH(K)

    slack = check_bound(bvh, Q, np.random.default_rng(7))
    print(f"[bound self-check] min over 200 sampled nodes of (bound - max leaf): {slack:.3e}"
          f"  -> {'VALID' if slack >= -1e-9 else 'BROKEN'}")

    Z_bvh, leaves, _ = bvh.partition(Q)
    Z_br, logZ_br = brute_partition(K, Q)
    rel = abs(Z_bvh - Z_br) / Z_br
    A_on = float(Q @ K[2000])
    logP = BETA * A_on - np.logaddexp(BETA * A_on, logZ_br)
    P_on = float(np.exp(logP))
    print(f"[main guide] M={M} guide=locus#2000 with 3 substitutions")
    print(f"  Z_bvh = {Z_bvh:.6e}   Z_brute = {Z_br:.6e}   rel_err = {rel:.3e}")
    print(f"  A_on = {A_on:.6e}   P_on = {P_on:.6f}")
    print(f"  leaves evaluated = {leaves}/{M} = {leaves/M:.4f}")
    print()

    # ---- metric (a): 5 random guides ------------------------------------
    errs = []
    for i in range(5):
        q = encode(np.random.default_rng(100 + i).integers(0, NB, L))
        zb, _, _ = bvh.partition(q)
        zr, _ = brute_partition(K, q)
        errs.append(abs(zb - zr) / zr)
    maxerr = max(errs)
    print("[metric (a)] max relative Z error over 5 random guides, M=4096:")
    print("  per-guide rel_err = " + ", ".join(f"{e:.3e}" for e in errs))
    print(f"  max = {maxerr:.3e}   -> {'PASS' if maxerr <= 1e-12 else 'FAIL'} (pass: <= 1e-12)")
    print()

    # ---- metric (b): fraction + ms/query at 4096 and 65536 --------------
    print("[metric (b)] fraction of leaves evaluated and ms/query:")
    for MM, reps in ((4096, 20), (65536, 5)):
        r = np.random.default_rng(0)
        s = r.integers(0, NB, size=(MM, L))
        KK = encode(s)
        q = encode(make_guide(s, 2000, 3, np.random.default_rng(1)))
        ix = BVH(KK)
        zb, lv, nd, ms = timed_partition(ix, q, reps)
        zr, _ = brute_partition(KK, q)
        # brute-force numpy timing for reference
        bt = []
        for _ in range(reps):
            t = time.perf_counter()
            brute_partition(KK, q)
            bt.append((time.perf_counter() - t) * 1e3)
        print(f"  M={MM:6d}: leaves={lv}/{MM} ({lv/MM:.4f})  nodes_visited={nd}  "
              f"BVH {ms:.3f} ms/query  | brute {np.median(bt):.3f} ms  "
              f"| rel_err={abs(zb-zr)/zr:.2e}")
    print()

    # ---- metric (c): Dinkelbach on the 1-SNP pair -----------------------
    t0 = 2000
    snp = 8
    Q_wt = encode(seqs[t0])
    mut = seqs[t0].copy()
    mut[snp] = (mut[snp] + 1) % NB
    Q_mut = encode(mut)
    c0 = 1.0                                       # not given by spec/paper; chosen

    F = K @ Q_mut
    G = K @ Q_wt + c0
    ratio = F / G
    t_br = int(np.argmax(ratio))
    r_br = float(ratio[t_br])

    lam = 0.0
    lams, ts, contrasts = [], [], []
    for _ in range(50):
        cvec = Q_mut - lam * Q_wt
        t, _ = bvh.argmax(cvec)
        fm = float(K[t] @ Q_mut)
        gm = float(K[t] @ Q_wt + c0)
        new = fm / gm
        lams.append(new)
        ts.append(t)
        contrasts.append(fm - lam * gm)            # F(lambda_k)
        done = abs(new - lam) < 1e-12
        lam = new
        if done:
            break
    iters = len(lams)
    mono_lam = all(lams[i + 1] >= lams[i] - 1e-12 for i in range(iters - 1))
    mono_F_noninc = all(contrasts[i + 1] <= contrasts[i] + 1e-12 for i in range(iters - 1))
    dA = float(K[t] @ Q_mut - K[t] @ Q_wt)
    sel = float(np.exp(BETA * dA))
    dA_br = float(K[t_br] @ Q_mut - K[t_br] @ Q_wt)
    sel_br = float(np.exp(BETA * dA_br))
    print("[metric (c)] Dinkelbach on 1-SNP pair (WT=guide of locus#2000, SNP at p=8):")
    print(f"  c0 = {c0} (chosen; not specified)")
    print("  lambda_k = " + ", ".join(f"{x:.6f}" for x in lams))
    print("  t_k      = " + ", ".join(str(x) for x in ts))
    print("  F(lambda_k) = " + ", ".join(f"{x:.3e}" for x in contrasts))
    print(f"  iterations = {iters}   -> {'PASS' if iters <= 10 else 'FAIL'} (<= 10)")
    print(f"  lambda_k non-decreasing: {mono_lam}")
    print(f"  F(lambda_k) non-increasing (measured): {mono_F_noninc}")
    print(f"  Dinkelbach argmax t = {ts[-1]}   brute argmax t = {t_br}   same: {ts[-1] == t_br}")
    print(f"  Dinkelbach ratio = {lam:.6f}   brute ratio = {r_br:.6f}   "
          f"rel_diff = {abs(lam-r_br)/r_br:.2e}")
    print(f"  A_mut = {float(K[ts[-1]] @ Q_mut):.6f}  A_wt = {float(K[ts[-1]] @ Q_wt):.6f}")
    print(f"  selectivity = exp(beta*dA) = {sel:.6f}   brute exp(beta*dA) = {sel_br:.6f}"
          f"   rel_diff = {abs(sel-sel_br)/sel_br:.2e}")
    print()
    print("Note: this tests BVH exactness/pruning and the Dinkelbach solver at reduced")
    print("scale.  It does NOT test 1M-scale timing or any biological number.")


if __name__ == "__main__":
    main()
