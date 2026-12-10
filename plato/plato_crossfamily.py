"""Cross-family Plato's Key: Qwen2.5-0.5B (896) <-> distilgpt2 (768), different tokenizers.

Answers TOP50 experiment #20 ("does Plato's Key transfer semantically?") on REAL data.
Different hidden dims and tokenizers, so:
  - align by CHARACTER: for each char, take the hidden of the token covering it (offset mapping)
  - PCA each model to a common D=64 (fit on TRAIN chars)
  - Procrustes (R,s) on TRAIN, evaluate held-out cosine + cross-retrieval
Non-tautological: everything fit on train, reported on held-out.
"""
import json, os
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MA, MB = "Qwen/Qwen2.5-0.5B", "distilgpt2"
LAYER = 8
D = 64
SEED = 0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plato_crossfamily_result.json")

TEXT = (
    "Attention maps a query into a key space and mixes values by softmax weights. "
    "Compression removes redundancy while preserving the information that matters. "
    "A rotation aligns two coordinate systems without changing pairwise distances. "
    "Retrieval finds the nearest memory for a query in a shared latent space. "
    "Knowledge distillation moves a small model toward a larger teacher. "
) * 12


def per_char_hidden(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModel.from_pretrained(name, dtype=torch.float32); m.eval()
    enc = tok(TEXT, return_offsets_mapping=True)       # plain lists: offsets are (start,end) tuples
    offsets = enc["offset_mapping"]
    ids = torch.tensor([enc["input_ids"]])
    nl = m.config.num_hidden_layers
    li = nl // 2                                       # mid-depth, valid for any model
    print(f"  {name}: layers={nl}, using hidden_states[{li}]")
    with torch.no_grad():
        h = m(ids, output_hidden_states=True).hidden_states[li][0].float().numpy()  # [ntok,D]
    del m
    C = len(TEXT)
    out = np.zeros((C, h.shape[1]), dtype=np.float32)
    seen = np.zeros(C, dtype=bool)
    for ti, off in enumerate(offsets):
        if off is None or len(off) < 2:
            continue
        st, en = int(off[0]), int(off[1])
        for c in range(st, min(en, C)):
            out[c] = h[ti]; seen[c] = True
    # fill uncovered chars with previous
    for c in range(1, C):
        if not seen[c]:
            out[c] = out[c - 1]
    return out, seen


print("forward A (Qwen)..."); Xa, sa = per_char_hidden(MA)
print("forward B (distilgpt2)..."); Yb, sb = per_char_hidden(MB)
mask = sa & sb
Xa, Yb = Xa[mask], Yb[mask]
C = Xa.shape[0]
print(f"aligned chars: {C}  dims A={Xa.shape[1]} B={Yb.shape[1]}")

rng = np.random.default_rng(SEED)
perm = rng.permutation(C); ntr = C // 2
tr, te = perm[:ntr], perm[ntr:]
mx, my = Xa[tr].mean(0), Yb[tr].mean(0)


def pca_fit(X, d):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:d].T  # [D, d]


def pca_apply(X, P, mean):
    return (X - mean) @ P


Pa, Pb = pca_fit(Xa[tr], D), pca_fit(Yb[tr], D)
Xtr = pca_apply(Xa[tr], Pa, mx); Ytr = pca_apply(Yb[tr], Pb, my)
Xte = pca_apply(Xa[te], Pa, mx); Yte = pca_apply(Yb[te], Pb, my)

C_ = Xtr.T @ Ytr
U, S, Vt = np.linalg.svd(C_)
R = Vt.T @ U.T
s = S.sum() / (Xtr ** 2).sum()
print(f"P1 s={s:.4f}  R ortho err={np.linalg.norm(R @ R.T - np.eye(D)):.2e}")


def cos(X, Y, R=None, s=1.0):
    Xm = X if R is None else s * X @ R.T
    a = Xm / (np.linalg.norm(Xm, axis=1, keepdims=True) + 1e-12)
    b = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float((a * b).sum(1).mean())


raw = cos(Xte, Yte)
aligned = cos(Xte, Yte, R, s)
print(f"P1 cosine held-out: raw={raw:.4f} -> plato={aligned:.4f}  (delta={aligned-raw:+.4f})")

# cross-retrieval: query in B space, adjoint to A, retrieve nearest A anchor
Qa = s * Yte @ R          # adjoint: <Q_B, sR K_A> = <sR^T Q_B, K_A>; row form Q_B @ R * s
Qn = Qa / (np.linalg.norm(Qa, axis=1, keepdims=True) + 1e-12)
Kn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-12)
sim = Qn @ Kn.T
top1 = float((sim.argmax(1) == np.arange(len(Qa))).mean())
k = 8
topk = np.argsort(-sim, 1)[:, :k]
topk_acc = float(np.mean([np.arange(len(Qa))[i] in topk[i] for i in range(len(Qa))]))
print(f"P2 cross-retrieval top-1={top1:.4f} top-{k}={topk_acc:.4f} (random {1/len(Qa):.4f})")

res = {"pair": [MA, MB], "layer": LAYER, "common_D": D, "aligned_chars": int(C),
       "train": int(ntr), "test": int(C - ntr), "scale_s": float(s),
       "R_ortho_err": float(np.linalg.norm(R @ R.T - np.eye(D))),
       "cos_heldout_raw": raw, "cos_heldout_plato": aligned, "delta": aligned - raw,
       "retrieval_top1": top1, "retrieval_top8": topk_acc, "random_top1": 1.0 / len(Qa)}
with open(OUT, "w") as f: json.dump(res, f, indent=2)
print("saved:", OUT)