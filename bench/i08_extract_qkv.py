"""I-08 — Extract REAL (Q,K,V) attention heads from a real LLM, formatted for XPv4.

Real model: Qwen2.5-0.5B-Instruct (local HF cache). Real text tokens, real forward
pass (hidden states), real projection weights, real RoPE. head_dim is 64 for this
model, so to reach the XPv4 D=128 target we concatenate two real adjacent heads
(documented caveat: D=128 is a 2-head concat, not a native 128-wide head; a native
D=128 head needs Llama-3 / Qwen2.5-7B, not available locally).

Outputs (next to this script): i08_qkv_L<layer>_H<heads>_T<tokens>.npz with arrays
q,k,v of shape [tokens, D=128] (float32) + a manifest dict, plus a .md record.
"""
import json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER = 0                      # which transformer layer to extract
N_TOKENS = 4096               # context length (real tokens)
HEAD_PAIRS = 2                # number of D=128 vectors per position (2 heads each)

TEXT = (
    "The XENO codec compresses BF16 weights losslessly. Attention heads produce "
    "queries, keys and values from the hidden state. Long context benchmarks such "
    "as RULER and Needle-in-a-Haystack stress retrieval over many tokens. "
) * 200

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
model.eval()

ids = tok(TEXT, return_tensors="pt", truncation=True, max_length=N_TOKENS)["input_ids"]
T = ids.shape[1]

with torch.no_grad():
    out = model(ids, output_hidden_states=True)
# hidden_states[LAYER] = input to layer LAYER (real)
h = out.hidden_states[LAYER][0]   # [T, hidden]

cfg = model.config
hidden = cfg.hidden_size
n_heads = cfg.num_attention_heads
n_kv = cfg.num_key_value_heads
hd = hidden // n_heads           # 64 here
# transformers 5.x moved rope_theta: read defensively, Qwen2.5 default is 1e6
theta = getattr(cfg, "rope_theta", None)
if theta is None:
    rp = getattr(cfg, "rope_parameters", None)
    theta = rp.get("rope_theta", 1000000.0) if isinstance(rp, dict) else 1000000.0

sd = model.state_dict()
pre = f"model.layers.{LAYER}.self_attn."
Wq = sd[pre + "q_proj.weight"]; bq = sd.get(pre + "q_proj.bias")
Wk = sd[pre + "k_proj.weight"]; bk = sd.get(pre + "k_proj.bias")
Wv = sd[pre + "v_proj.weight"]; bv = sd.get(pre + "v_proj.bias")

def proj(x, W, b):
    y = x @ W.t()
    return y + b if b is not None else y

q = proj(h, Wq, bq)   # [T, n_heads*hd]
k = proj(h, Wk, bk)   # [T, n_kv*hd]
v = proj(h, Wv, bv)

def rope(x, nheads):
    x = x.view(T, nheads, hd)
    pos = torch.arange(T, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = pos[:, None] * inv[None, :]          # [T, hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)      # [T, hd]
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    def rot(t):
        half = t.shape[-1] // 2
        return torch.cat([-t[..., half:], t[..., :half]], dim=-1)
    return (x * cos + rot(x) * sin).reshape(T, -1)

q = rope(q, n_heads)
k = rope(k, n_kv)

# K,V have n_kv heads (GQA) -> repeat to n_heads so Q,K,V align head-by-head (real weights)
rep = n_heads // n_kv
k = k.view(T, n_kv, hd).repeat_interleave(rep, dim=1).reshape(T, -1)
v = v.view(T, n_kv, hd).repeat_interleave(rep, dim=1).reshape(T, -1)

# D=128 by concatenating two real adjacent heads
D = 128
npairs = min(HEAD_PAIRS, n_heads // 2)
def to128(x):
    x = x.view(T, n_heads, hd)
    cols = []
    for p in range(npairs):
        cols.append(x[:, 2 * p, :]); cols.append(x[:, 2 * p + 1, :])
    return torch.cat(cols, dim=-1).numpy().astype(np.float32)  # [T, npairs*128]

Q128, K128, V128 = to128(q), to128(k), to128(v)

tag = f"L{LAYER}_H{npairs}x{D}_T{T}"
out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"i08_qkv_{tag}.npz")
np.savez_compressed(out_npz, q=Q128, k=K128, v=V128)
manifest = {
    "model": MODEL, "layer": LAYER, "tokens": int(T), "hidden": hidden,
    "n_heads": n_heads, "n_kv_heads": n_kv, "native_head_dim": hd,
    "D_saved": D, "vectors_per_pos": int(npairs),
    "caveat": f"native head_dim={hd}; D=128 obtained by concatenating 2 real adjacent heads (post-RoPE, GQA-repeated)",
    "shapes": {"q": list(Q128.shape), "k": list(K128.shape), "v": list(V128.shape)},
    "rope_theta": theta, "dtype": "float32",
}
with open(os.path.join(os.path.dirname(out_npz), f"i08_qkv_{tag}.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print(json.dumps(manifest, indent=2))
print("saved:", out_npz)
# sanity: real data, non-degenerate
print("q stats: mean %.4f std %.4f  | k std %.4f | v std %.4f" %
      (Q128.mean(), Q128.std(), K128.std(), V128.std()))