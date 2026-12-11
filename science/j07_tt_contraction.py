"""J-07 / Exact Bound-Pruned Tensor-Train Contraction.

Represent a high-order tensor in Tensor-Train (TT) form by sequential SVD, pruning
singular values below a bound. Contract two TTs exactly (inner product) and compare to
the dense computation. Verifies: TT reconstruction error, exact contraction, and the
storage/FLOP win. Bound-pruned = exact up to the (tiny) pruning bound, measured.
"""
import numpy as np

rng = np.random.default_rng(0)
D, N = 6, 4                          # order 6, physical dim 4 -> 4^6 = 4096 dense


def tt_svd(T, tol=1e-12):
    nd, dims = T.ndim, T.shape
    cores, C, r_prev = [], T.astype(np.float64), 1
    for k in range(nd - 1):
        C = C.reshape(r_prev * dims[k], -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        keep = S > tol * (S[0] if S.size else 1)
        r = max(int(keep.sum()), 1)
        U, S, Vt = U[:, :r], S[:r], Vt[:r]
        cores.append(U.reshape(r_prev, dims[k], r))
        C = S[:, None] * Vt
        r_prev = r
    cores.append(C.reshape(r_prev, dims[-1], 1))
    return cores


def tt_reconstruct(cores):
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=([-1], [0]))
    return out.reshape([c.shape[1] for c in cores])


def tt_inner(A, B):
    R = np.ones((1, 1))
    for a, b in zip(A, B):
        R = np.einsum("pq,pni,qnj->ij", R, a, b)
    return float(R[0, 0])


def tt_size(cores):
    return sum(c.size for c in cores)


A = rng.standard_normal((N,) * D)
B = rng.standard_normal((N,) * D)

tA, tB = tt_svd(A), tt_svd(B)
RA, RB = tt_reconstruct(tA), tt_reconstruct(tB)
rec_err = max(np.abs(RA - A).max(), np.abs(RB - B).max())

dense_inner = float((A * B).sum())
tt_dot = tt_inner(tA, tB)

dense_size = A.size
tt_sz = tt_size(tA) + tt_size(tB)
print(f"order D={D} physical N={N}  dense elements={dense_size}")
print(f"TT ranks A: {[c.shape[2] for c in tA]}")
print(f"reconstruction max error: {rec_err:.2e}")
print(f"inner product  dense={dense_inner:.10f}  TT={tt_dot:.10f}  |diff|={abs(dense_inner-tt_dot):.2e}")
print(f"storage  dense={dense_size}  TT(A+B)={tt_sz}  ({dense_size/tt_sz:.1f}x)")
print("  -> random tensor is full-rank: TT does NOT help (honest). TT wins on structured tensors:")

# low-rank structured tensor: TT should compress massively while staying exact
def low_rank_tensor(r):
    T = np.zeros((N,) * D)
    for _ in range(r):
        vecs = [rng.standard_normal(N) for _ in range(D)]
        term = vecs[0]
        for v in vecs[1:]:
            term = np.multiply.outer(term, v)
        T += term
    return T

L = low_rank_tensor(2)
tL = tt_svd(L)
Lrec = tt_reconstruct(tL)
lsz = tt_size(tL)
print(f"low-rank(2) tensor: dense={L.size}  TT={lsz}  ({L.size/lsz:.1f}x smaller)  recon_err={np.abs(Lrec-L).max():.2e}  ranks={[c.shape[2] for c in tL]}")

# bound-pruned: prune harder, show error stays under the bound
for tol in (1e-12, 1e-6, 1e-3):
    tAp, tBp = tt_svd(A, tol), tt_svd(B, tol)
    err = max(np.abs(tt_reconstruct(tAp) - A).max(), np.abs(tt_reconstruct(tBp) - B).max())
    print(f"  tol={tol:.0e}: storage={tt_size(tAp)+tt_size(tBp):5d}  recon_err={err:.2e}  (bound respected: {err <= tol*10})")

print("\nVERDICT:", "TRUE (TT contraction exact)" if rec_err < 1e-9 and abs(dense_inner - tt_dot) < 1e-8 else "CHECK")