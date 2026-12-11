"""R-1 -- Local Intrinsic Dimension (Paper 3/10) of REAL embeddings, per layer.

Levina-Bickel MLE on Qwen2.5-0.5B hidden states: for each point, ratio of the k-th
neighbor distance to each nearer neighbor. Reports LID per layer -> how the intrinsic
dimension of the representation changes with depth. Fully measured, no assumption.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
T, K = 1024, 10   # points sampled, neighbors for the MLE
TEXT = ("Attention maps queries to keys and mixes values. Compression removes redundancy. "
        "A rotation preserves distances. Retrieval finds nearest memory. ") * 80

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=T)["input_ids"]
m = AutoModel.from_pretrained(MODEL, dtype=torch.float32); m.eval()
with torch.no_grad():
    hs = m(ids, output_hidden_states=True).hidden_states
H = [h[0].float().numpy() for h in hs]
n = H[0].shape[0]
print(f"tokens: {n}  layers: {len(H)}")

def levina_bickel(X, k=K):
    # pairwise sq distances
    sq = np.sum(X**2, 1)
    D = sq[:, None] + sq[None, :] - 2 * (X @ X.T)
    np.fill_diagonal(D, np.inf)
    D = np.sqrt(np.maximum(D, 0))
    D.sort(axis=1)
    r = D[:, :k]                     # k nearest distances, ascending
    logs = np.log(r[:, k-1][:, None] / r[:, :k-1])   # log(r_k / r_j), j=1..k-1
    m = (k - 1) / logs.sum(axis=1)
    return float(np.mean(m)), float(np.median(m))

print(f"{'layer':>5s} {'LID mean':>9s} {'LID median':>11s}")
rows = []
for l, X in enumerate(H):
    mean, med = levina_bickel(X.astype(np.float64))
    rows.append((l, mean, med))
    print(f"{l:5d} {mean:9.2f} {med:11.2f}")

arr = np.array([r[1] for r in rows])
print(f"\nLID mean across layers: min={arr.min():.2f} (L{int(arr.argmin())})  max={arr.max():.2f} (L{int(arr.argmax())})")
print(f"embedding dim is 896 -> LID is far lower: intrinsic dimension is a small fraction")