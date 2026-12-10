"""I-06 — XENO codec decompression bandwidth vs working-set size (L3 -> DRAM).

For sizes straddling L3 (4 MiB) and the codec's non-temporal threshold (16 MiB):
compress a real-ish BF16 block with xeno_py, then measure decompression throughput
(output bytes / wall time). Also measures a raw sequential-read bandwidth ceiling
(numpy sum over the same buffer). Reports decompress/raw ratio per size = the curve.
Ground rule: every number measured, nothing assumed.
"""
import sys, time
import numpy as np
sys.path.insert(0, r"C:\Users\Yuri\Documents\xeno-repos\xenocodec")
import xeno_py

def synth_bf16(n, seed=7):
    rng = np.random.default_rng(seed)
    x = (0.02 * rng.standard_normal(n, dtype=np.float32))
    from xeno_py.bf16 import f32_to_bf16
    return f32_to_bf16(x)

def raw_read_bw(buf, rounds=5):
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        s = float(np.sum(buf.view(np.float32)))  # memory-bound sequential read
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return buf.nbytes / best / 1e9, s  # GB/s

def xeno_decomp_bw(raw, rounds):
    payload, off = xeno_py.compress_bf16(raw)
    n = raw.size
    best = 1e9
    for _ in range(rounds):
        t0 = time.perf_counter()
        out = xeno_py.decompress_bf16(payload, off, n)
        dt = time.perf_counter() - t0
        best = min(best, dt)
    assert np.array_equal(out[:n], raw), "roundtrip mismatch"
    return raw.nbytes / best / 1e9, len(payload) / raw.nbytes  # GB/s, ratio

print(f"{'size':>8s} {'rawBW GB/s':>11s} {'xenoDec GB/s':>13s} {'ratio':>7s} {'comp ratio':>11s} {'regime':>10s}")
for mb in (1, 4, 16, 64, 256):
    n = mb * 1024 * 1024 // 2  # uint16 elements
    raw = synth_bf16(n)
    rounds = 20 if mb <= 16 else 5
    rbw, _ = raw_read_bw(raw)
    dbw, cratio = xeno_decomp_bw(raw, rounds)
    regime = "L3" if mb <= 4 else ("NT-thresh" if mb == 16 else "DRAM")
    print(f"{mb:>6d}MB {rbw:>11.2f} {dbw:>13.2f} {dbw/rbw:>7.3f} {cratio:>11.4f} {regime:>10s}")