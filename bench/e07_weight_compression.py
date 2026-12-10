"""E7 - Lossless compression of the full Qwen2.5-0.5B weights.

XENO BF16 codec vs zstd -19 and lzma -9 on the real checkpoint, every tensor in
16 MiB blocks; the roundtrip must be bit-exact on the uint16 BF16 payload.
"""
import lzma
import os
import time

import numpy as np
import zstandard as zstd
from safetensors import safe_open

import sys
sys.path.insert(0, r"C:\Users\Yuri\Documents\xeno-repos\xenocodec")
import xeno_py

CKPT = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                    "models--Qwen--Qwen2.5-0.5B", "snapshots",
                    "060db6499f32faf8b98477b0a26969ef7d8b9987", "model.safetensors")

stats = {k: dict(raw=0, xeno=0, zstd=0, lzma=0, tx=0, tz=0, tl=0) for k in ("all",)}
ZC_LEVEL = int(os.environ.get("ZC", 19))
LZ_PRESET = int(os.environ.get("LZ", 9))
zc = zstd.ZstdCompressor(level=ZC_LEVEL)
# shortcut: incremental per-tensor JSONL so a server restart never loses all data;
# upgrade to a single atomic save once the run is known to complete in one sitting.
import json as _json
JL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e07_per_tensor.jsonl")
open(JL, "w", encoding="utf-8").close()  # truncate at start
with safe_open(CKPT, framework="pt") as f:
    for name in f.keys():
        import torch
        t = f.get_tensor(name)
        if t.numel() < 4096:
            continue
        if t.dtype == torch.bfloat16:
            raw = t.contiguous().view(torch.int16).reshape(-1).numpy().view(np.uint16)
        elif t.dtype == torch.float32:
            from xeno_py.bf16 import f32_to_bf16
            raw = f32_to_bf16(np.ascontiguousarray(t.numpy()))
        else:
            continue
        nbytes = raw.nbytes

        t0 = time.perf_counter()
        payload, off = xeno_py.compress_bf16(raw)
        tx = time.perf_counter() - t0
        back = xeno_py.decompress_bf16(payload, off, ((len(raw) + xeno_py.v7.BLK - 1) // xeno_py.v7.BLK) * xeno_py.v7.BLK)[:len(raw)]
        assert np.array_equal(back, raw), f"XENO roundtrip mismatch on {name}"

        buf = raw.tobytes()
        t0 = time.perf_counter()
        z = zc.compress(buf)
        tz = time.perf_counter() - t0
        t0 = time.perf_counter()
        l = lzma.compress(buf, preset=LZ_PRESET)
        tl = time.perf_counter() - t0

        for k, v in (("raw", nbytes), ("xeno", len(off) + payload.nbytes),
                     ("zstd", len(z)), ("lzma", len(l)), ("tx", tx), ("tz", tz), ("tl", tl)):
            stats["all"][k] += v

        with open(JL, "a", encoding="utf-8") as _jf:
            _jf.write(_json.dumps({"tensor": name, "shape": list(t.shape),
                "raw": nbytes, "xeno": len(off) + payload.nbytes,
                "zstd": len(z), "lzma": len(l), "tx": tx, "tz": tz, "tl": tl}) + "\n")

s = stats["all"]
print(f"tensors compressed: raw {s['raw']/1e6:.1f} MB")
for k in ("xeno", "zstd", "lzma"):
    print(f"  {k:5s} {s[k]/1e6:7.1f} MB  ratio {s[k]/s['raw']:.4f}  "
          f"speed {s['raw']/1e6/max(s['t'+k[0]], 1e-9):7.1f} MB/s")
print("  XENO roundtrip: bit-exact on every tensor")
from common import save_json
save_json("e07_weight_compression.json", s)
