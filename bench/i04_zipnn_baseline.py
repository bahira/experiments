"""I-04 — ZipNN baseline on the SAME Qwen2.5-0.5B checkpoint as e07.

Mirrors e07's tensor selection (>=4096 elements, BF16) and compresses each tensor's
raw BF16 bytes with ZipNN (input_format=byte, bytearray_dtype=bfloat16, method=AUTO).
Incremental per-tensor JSONL so a server restart never loses all data.
Ground rule: ratio = sum(compressed)/sum(raw), measured, never assumed.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

from zipnn import ZipNN

CKPT = r"C:\Users\Yuri\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors"
JL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "i04_zipnn_per_tensor.jsonl")
open(JL, "w", encoding="utf-8").close()

zc = ZipNN(input_format="byte", bytearray_dtype="bfloat16", method="AUTO")
raw_tot = comp_tot = 0
t_comp = 0.0
n = 0

with safe_open(CKPT, framework="pt") as f:
    for name in f.keys():
        t = f.get_tensor(name)
        if t.numel() < 4096:
            continue
        if t.dtype != torch.bfloat16:
            continue
        raw = t.contiguous().view(torch.int16).reshape(-1).numpy().view(np.uint16)
        raw_bytes = raw.tobytes()
        t0 = time.perf_counter()
        comp = zc.compress(raw_bytes)
        dt = time.perf_counter() - t0
        raw_tot += len(raw_bytes)
        comp_tot += len(comp)
        t_comp += dt
        n += 1
        with open(JL, "a", encoding="utf-8") as jf:
            jf.write(json.dumps({"tensor": name, "raw": len(raw_bytes),
                                 "zipnn": len(comp), "t": dt}) + "\n")

print(f"tensors compressed: {n}")
print(f"raw   {raw_tot/1e6:.1f} MB")
print(f"zipnn {comp_tot/1e6:.1f} MB  ratio {comp_tot/raw_tot:.4f}  speed {raw_tot/1e6/max(t_comp,1e-9):.1f} MB/s")