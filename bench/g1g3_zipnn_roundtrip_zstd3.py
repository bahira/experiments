"""G1 + G3 — ZipNN bit-exact roundtrip + fair zstd -3 baseline, on Qwen2.5-0.5B.

G1: for every tensor (>=4096, BF16), ZipNN compress -> decompress must equal the
    original raw bytes (assert). This closes the "ZipNN roundtrip not verified" gap.
G3: also compress the same bytes with zstd level 3 (the level ZipNN embeds), next to
    the existing zstd -19, for an apples-to-apples baseline.
Incremental JSONL so a server restart keeps partial data.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import zstandard as zstd
from safetensors import safe_open

from zipnn import ZipNN

CKPT = r"C:\Users\Yuri\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors"
JL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g1g3_per_tensor.jsonl")
open(JL, "w", encoding="utf-8").close()

zc = ZipNN(input_format="byte", bytearray_dtype="bfloat16", method="AUTO")
z3 = zstd.ZstdCompressor(level=3)

raw_tot = zp_tot = z3_tot = 0
n = 0
mismatch = 0
t_zp = 0.0
with safe_open(CKPT, framework="pt") as f:
    for name in f.keys():
        t = f.get_tensor(name)
        if t.numel() < 4096 or t.dtype != torch.bfloat16:
            continue
        raw = t.contiguous().view(torch.int16).reshape(-1).numpy().view(np.uint16)
        raw_bytes = raw.tobytes()

        t0 = time.perf_counter()
        comp = zc.compress(raw_bytes)
        back = zc.decompress(comp)
        dt = time.perf_counter() - t0
        t_zp += dt
        # normalise possible bytearray/memoryview
        back_b = bytes(back)
        ok = back_b == raw_bytes
        if not ok:
            mismatch += 1

        z3c = z3.compress(raw_bytes)

        raw_tot += len(raw_bytes)
        zp_tot += len(comp)
        z3_tot += len(z3c)
        n += 1
        with open(JL, "a", encoding="utf-8") as jf:
            jf.write(json.dumps({"tensor": name, "raw": len(raw_bytes),
                                 "zipnn": len(comp), "zstd3": len(z3c),
                                 "roundtrip_ok": ok, "t": dt}) + "\n")

print(f"tensors: {n}")
print(f"raw   {raw_tot/1e6:.1f} MB")
print(f"zipnn {zp_tot/1e6:.1f} MB  ratio {zp_tot/raw_tot:.4f}")
print(f"zstd3 {z3_tot/1e6:.1f} MB  ratio {z3_tot/raw_tot:.4f}")
print(f"ZipNN roundtrip bit-exact: {mismatch == 0}  ({mismatch} mismatches)")
sys.exit(0 if mismatch == 0 else 1)