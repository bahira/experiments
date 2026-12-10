"""Plato's Key on REAL hidden states + neuron adjustment (P1-P3).

Fills the honest limit of xpv4-plato-telepathy ("rotations fitted on synthetic anchors,
not real model hidden states"). Two REAL models with the same tokenizer and hidden dim:
  A (donor)   = Qwen2.5-0.5B          (base)
  B (receiver)= Qwen2.5-0.5B-Instruct  ("the model above": instruction-aligned teacher)
Real text, real forward passes, real hidden states at a given layer.

P1: fit Plato's Key (orthogonal R + scale s) by closed-form Procrustes on TRAIN anchors.
P2: cross-model retrieval retention on HELD-OUT anchors (query in B -> adjoint -> A index).
P3: neuron adjustment -- apply the key to the student's held-out activations and measure
    the cosine toward the teacher BEFORE vs AFTER (generalization, not the fit set).

All numbers measured and printed; a non-tautological test because R,s are fit on TRAIN only.
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"
INSTR = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER = 12
T = 2048
SEED = 0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plato_real_result.json")

TEXT = (
    "Attention maps a query into a key space and mixes values by softmax weights. "
    "Compression removes redundancy while preserving the information that matters. "
    "A rotation aligns two coordinate systems without changing distances. "
    "Retrieval finds the nearest memory for a query in a shared latent space. "
) * 80

torch.manual_seed(SEED)
np.random.seed(SEED)

tok = AutoTokenizer.from_pretrained(BASE)
ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=T)["input_ids"]
Tt = ids.shape[1]
print(f"tokens: {Tt}")


def hidden_states(model_name):
    m = AutoModel.from_pretrained(model_name, dtype=torch.float32)
    m.eval()
    with torch.no_grad():
        out = m(ids, output_hidden_states=True)
    h = out.hidden_states[LAYER][0].float().numpy()   # [T, hidden]
    del m
    return h

print("forward A (base)...");     X_all = hidden_states(BASE)
print("forward B (instruct)..."); Y_all = hidden_states(INSTR)
print("shapes", X_all.shape, Y_all.shape)
assert X_all.shape == Y_all.shape, "hidden dims must match for exact Procrustes"

# ---- train/test split on tokens ----
rng = np.random.default_rng(SEED)
perm = rng.permutation(Tt)
ntr = Tt // 2
tr, te = perm[:ntr], perm[ntr:]
Xtr, Ytr = X_all[tr], Y_all[tr]
Xte, Yte = X_all[te], Y_all[te]

# center using TRAIN means (applied to both splits)
mx, my = Xtr.mean(0), Ytr.mean(0)


def procrustes(X, Y):
    Xc, Yc = X - mx, Y - my
    C = Xc.T @ Yc
    U, S, Vt = np.linalg.svd(C)
    R = Vt.T @ U.T                       # maps B-space query back via adjoint; Y ~= s X R^T
    s = S.sum() / (Xc ** 2).sum()
    return R, s


R, s = procrustes(Xtr, Ytr)
print(f"P1 fitted: scale s={s:.4f}  R orthogonal err={np.linalg.norm(R @ R.T - np.eye(R.shape[0])):.2e}")


def map_X_to_Y(X):  # Y ~= s * X @ R.T  (base -> teacher space)
    return s * (X - mx) @ R.T + my


def align_cos(X, Y):  # mean cosine between mapped X and Y
    Xm = map_X_to_Y(X)
    a = Xm / (np.linalg.norm(Xm, axis=1, keepdims=True) + 1e-12)
    b = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float((a * b).sum(1).mean())


cos_tr = align_cos(Xtr, Ytr)
cos_te = align_cos(Xte, Yte)
print(f"P1 alignment cosine  train={cos_tr:.4f}  held-out={cos_te:.4f}")

# ---- P2: cross-model retrieval retention on held-out anchors ----
# donor A holds Xte as its key index. Receiver query y_B in B space -> adjoint into A space.
# adjoint: <Q_B, sR K_A> = <sR^T Q_B, K_A>  =>  Q_A = s * R.T @ Q_B  (row-vector: Q_B @ R * s)
def adjoint_to_A(QB):  # QB [n,D] in B space -> [n,D] in A space (centered)
    return s * (QB - my) @ R


Qa = adjoint_to_A(Yte)          # queries expressed in A space
Akeys = Xte - mx               # donor index (A space, centered)
# normalise for cosine retrieval
Qn = Qa / (np.linalg.norm(Qa, axis=1, keepdims=True) + 1e-12)
Kn = Akeys / (np.linalg.norm(Akeys, axis=1, keepdims=True) + 1e-12)
sim = Qn @ Kn.T                # [n, n]
top1 = sim.argmax(1)
retention = float((top1 == np.arange(len(Qa))).mean())
# random baseline: expected top-1 chance = 1/n
print(f"P2 retrieval retention top-1 (held-out) = {retention:.4f}  (random baseline 1/{len(Qa)}={1/len(Qa):.4f})")

# also top-k retention
k = 8
topk = np.argsort(-sim, axis=1)[:, :k]
ret_k = float(np.mean([np.arange(len(Qa))[i] in topk[i] for i in range(len(Qa))]))
print(f"P2 retrieval retention top-{k} (held-out) = {ret_k:.4f}")

# ---- P3: neuron adjustment toward the teacher on held-out ----
before = align_cos(Xte * 0 + Xte, Yte)   # cosine of raw student vs teacher (no key)
# raw cosine without centering/mapping:
def raw_cos(X, Y):
    a = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    b = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float((a * b).sum(1).mean())
raw = raw_cos(Xte, Yte)
after = cos_te
print(f"P3 neuron adj: cosine(student,teacher) raw={raw:.4f} -> after key={after:.4f}  (delta={after-raw:+.4f})")

res = {
    "pair": [BASE, INSTR], "layer": LAYER, "tokens": int(Tt), "train": int(ntr), "test": int(Tt - ntr),
    "scale_s": float(s), "R_ortho_err": float(np.linalg.norm(R @ R.T - np.eye(R.shape[0]))),
    "align_cos_train": cos_tr, "align_cos_heldout": cos_te,
    "retrieval_top1": retention, "retrieval_top8": ret_k, "random_top1": 1.0 / len(Qa),
    "neuron_raw_cos": raw, "neuron_after_cos": after, "neuron_delta": after - raw,
}
with open(OUT, "w") as f:
    json.dump(res, f, indent=2)
print("saved:", OUT)