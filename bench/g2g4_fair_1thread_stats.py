"""G2 + G4 — Fair throughput at 1 thread each, and N-run statistics.

Same 169 tensors as e07. Every codec pinned to ONE thread so the MB/s comparison is
apples-to-apples (XENO is OpenMP, ZipNN auto-threads, zstd/lzma single-thread):
  - XENO : OMP_NUM_THREADS=1 set BEFORE importing xeno (OpenMP reads it at init)
  - ZipNN: threads=1
  - zstd : single-thread by nature (level 3 and 19)
For G4 statistics, the whole model pass is repeated N_RUNS times and per-codec
throughput median/std are reported. Compression ratios are deterministic and
reported once. Incremental JSONL per run.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"          # pin XENO to 1 thread (before import)
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import statistics
import sys
import time

import numpy as np
import torch
import zstandard as zstd
from safetensors import safe_open

sys.path.insert(0, r"C:\Users\Yuri\Documents\xeno-repos\xenocodec")
import xeno_py
from zipnn import ZipNN

CKPT = r"C:\Users\Yuri\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors"
N_RUNS = int(os.environ.get("N_RUNS", 3))
JL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g2g4_per_run.jsonl")
open(JL, "w", encoding="utf-8").close()

zc = ZipNN(input_format="byte", bytearray_dtype="bfloat16", method="AUTO", threads=1)
z3 = zstd.ZstdCompressor(level=3)
z19 = zstd.ZstdCompressor(level=19)

# load all tensors once (bytes + uint16)
tensors = []
with safe_open(CKPT, framework="pt") as f:
    for name in f.keys():
        t = f.get_tensor(name)
        if t.numel() < 4096 or t.dtype != torch.bfloat16:
            continue
        raw = t.contiguous().view(torch.int16).reshape(-1).numpy().view(np.uint16)
        tensors.append((name, raw, raw.tobytes()))
raw_tot = sum(len(b) for _, _, b in tensors)
print(f"tensors: {len(tensors)}  raw {raw_tot/1e6:.1f} MB")

comp = {"xeno": 0, "zipnn": 0, "zstd3": 0, "zstd19": 0}
runs = {k: [] for k in ("xeno", "zipnn", "zstd3", "zstd19")}  # MB/s per run

for r in range(N_RUNS):
    t_acc = {k: 0.0 for k in runs}
    for name, raw, rb in tensors:
        t0 = time.perf_counter(); payload, off = xeno_py.compress_bf16(raw); t_acc["xeno"] += time.perf_counter() - t0
        t0 = time.perf_counter(); c = zc.compress(rb); t_acc["zipnn"] += time.perf_counter() - t0
        t0 = time.perf_counter(); a = z3.compress(rb); t_acc["zstd3"] += time.perf_counter() - t0
        t0 = time.perf_counter(); b = z19.compress(rb); t_acc["zstd19"] += time.perf_counter() - t0
        if r == 0:
            comp["xeno"] += len(payload) + len(off); comp["zipnn"] += len(c)
            comp["zstd3"] += len(a); comp["zstd19"] += len(b)
    for k in runs:
        runs[k].append(raw_tot / 1e6 / max(t_acc[k], 1e-9))
    with open(JL, "a", encoding="utf-8") as jf:
        jf.write(json.dumps({"run": r, "MBps": {k: runs[k][-1] for k in runs}}) + "\n")
    print(f"run {r}: " + "  ".join(f"{k}={runs[k][-1]:.1f}MB/s" for k in runs))

print("\n=== 1-thread, summary ===")
print(f"{'codec':7s} {'ratio':>7s} {'median MB/s':>12s} {'std':>7s}")
for k in ("xeno", "zipnn", "zstd3", "zstd19"):
    med = statistics.median(runs[k])
    sd = statistics.pstdev(runs[k])
    print(f"{k:7s} {comp[k]/raw_tot:7.4f} {med:12.1f} {sd:7.2f}")