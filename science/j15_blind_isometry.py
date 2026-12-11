"""J-15 / XENO-BLIND-ISOMETRY -- verify isometry-preserving search on REAL embeddings.

Claim (paper): applying a secret orthogonal rotation R to keys and queries before
indexing leaves Euclidean retrieval bit-for-bit identical (argmax, ball bound), while
the axis-aligned AABB bound is NOT invariant; and R is recoverable from plaintext/
ciphertext pairs (security boundary = obfuscation, not encryption).

We do it for real: real Qwen hidden states -> PCA 64D -> rotate -> compare retrieval,
ball bound, box bound, and Procrustes recovery of R.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
MODEL = "Qwen/Qwen2.5-0.5B"
TEXT = ("Attention maps a query into a key space. Compression removes redundancy. "
        "A rotation preserves distances. Retrieval finds nearest memory. ") * 60

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=1024)["input_ids"]
m = AutoModel.from_pretrained(MODEL, dtype=torch.float32); m.eval()
with torch.no_grad():
    H = m(ids, output_hidden_states=True).hidden_states[12][0].float().numpy()
D = 64
Xc = H - H.mean(0)
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
E = Xc @ Vt[:D].T                       # [N, 64] real embeddings
N = E.shape[0]
print(f"real embeddings: N={N} D={D}")

# random orthogonal secret rotation
A = np.random.randn(D, D)
R, _ = np.linalg.qr(A)
assert np.allclose(R @ R.T, np.eye(D), atol=1e-9)

# keys = E, queries = E (self-retrieval) ; rotate both
K, Q = E.copy(), E.copy()
Kt, Qt = K @ R.T, Q @ R.T               # K~ = R K (row form), Q~ = R Q

def argmax_all(Qm, Km):
    sim = Qm @ Km.T
    np.fill_diagonal(sim, -np.inf)
    return sim.argmax(1)

a0 = argmax_all(Q, K)
a1 = argmax_all(Qt, Kt)
print(f"argmax identical under rotation: {np.array_equal(a0, a1)}  ({a0[0]} == {a1[0]})")

# ball bound for a page: UB_ball = <q,mean> + ||q|| * radius
pg = np.arange(0, 256)
mean = K[pg].mean(0); radius = np.linalg.norm(K[pg] - mean, axis=1).max()
q = Q[0]
ub_ball_plain = q @ mean + np.linalg.norm(q) * radius
mean_t = Kt[pg].mean(0); radius_t = np.linalg.norm(Kt[pg] - mean_t, axis=1).max()
qt = Qt[0]
ub_ball_rot = qt @ mean_t + np.linalg.norm(qt) * radius_t
print(f"UB_ball shift under rotation: {abs(ub_ball_plain - ub_ball_rot):.2e}  (plain {ub_ball_plain:.4f} rot {ub_ball_rot:.4f}, rel {abs(ub_ball_plain-ub_ball_rot)/max(1e-9,abs(ub_ball_plain)):.2e})")

# box bound (AABB): axis-aligned lo/hi
lo, hi = K[pg].min(0), K[pg].max(0)
ub_box_plain = np.minimum(np.where(q > 0, hi, lo) @ q, np.where(q > 0, hi, lo) @ q)  # simple support bound
ub_box_plain = ((np.where(q > 0, hi * q, lo * q)).sum())
lo_t, hi_t = Kt[pg].min(0), Kt[pg].max(0)
ub_box_rot = ((np.where(qt > 0, hi_t * qt, lo_t * qt)).sum())
print(f"UB_box shift under rotation: {abs(ub_box_plain - ub_box_rot):.4f}  (expect NON-zero: AABB not invariant)")

# security boundary: recover R from plaintext/ciphertext pairs via Procrustes
# Kt = K @ R.T  =>  orthogonal Procrustes M=R.T : M = U Vt with svd(K.T @ Kt)=U S Vt
U, S, Vt2 = np.linalg.svd(K.T @ Kt)
M_hat = U @ Vt2
R_rec = M_hat.T
rec_err = np.linalg.norm(R_rec - R)
cos = np.trace(R_rec.T @ R) / D
print(f"Procrustes recovery of R from (K, K~): ||R_rec - R|| = {rec_err:.2e}  cos = {cos:.6f}  (=> R is recoverable)")
