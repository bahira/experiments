"""Per-layer Plato's Key: which layer transfers best?

Same-family pair (Qwen2.5-0.5B base <-> -Instruct, hidden 896). For EVERY layer l,
fit Procrustes (R,s) on TRAIN tokens and report the HELD-OUT alignment cosine.
Finds where cross-model transfer is maximal. Non-tautological (train/test split).
"""
import json, os
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE, INSTR = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
T, SEED = 2048, 0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plato_perlayer_result.json")
TEXT = ("Attention maps a query into a key space and mixes values by softmax weights. "
        "Compression removes redundancy while preserving the information that matters. "
        "A rotation aligns two coordinate systems without changing distances. "
        "Retrieval finds the nearest memory for a query in a shared latent space. ") * 80

tok = AutoTokenizer.from_pretrained(BASE)
ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=T)["input_ids"]
Tt = ids.shape[1]

def all_layers(name):
    m = AutoModel.from_pretrained(name, dtype=torch.float32); m.eval()
    with torch.no_grad():
        hs = m(ids, output_hidden_states=True).hidden_states
    arr = [h[0].float().numpy() for h in hs]   # list of [T,896], index 0=emb .. n=last
    del m
    return arr

print("forward A..."); A = all_layers(BASE)
print("forward B..."); B = all_layers(INSTR)
L = min(len(A), len(B))
print(f"layers available: {L} (incl. embedding)  tokens: {Tt}")

rng = np.random.default_rng(SEED)
perm = rng.permutation(Tt); ntr = Tt // 2
tr, te = perm[:ntr], perm[ntr:]

def cos_map(X, Y, R, s, mx, my):
    Xm = s * (X - mx) @ R.T + my
    a = Xm / (np.linalg.norm(Xm, axis=1, keepdims=True) + 1e-12)
    b = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return float((a * b).sum(1).mean())

rows = []
for l in range(L):
    Xtr, Ytr = A[l][tr], B[l][tr]
    Xte, Yte = A[l][te], B[l][te]
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mx, Ytr - my
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    R = Vt.T @ U.T
    s = S.sum() / (Xc ** 2).sum()
    c_te = cos_map(Xte, Yte, R, s, mx, my)
    c_raw = cos_map(Xte, Yte, np.eye(Xte.shape[1]), 1.0, np.zeros(Xte.shape[1]), np.zeros(Yte.shape[1]))
    rows.append({"layer": l, "s": float(s), "cos_raw": c_raw, "cos_plato": c_te})
    print(f"L{l:2d}: raw={c_raw:+.4f}  plato={c_te:.4f}  s={s:.4f}")

best = max(rows, key=lambda r: r["cos_plato"])
print(f"\nBEST layer: L{best['layer']}  plato cosine={best['cos_plato']:.4f}  (raw {best['cos_raw']:+.4f})")
with open(OUT, "w") as f:
    json.dump(rows, f, indent=2)
print("saved:", OUT)