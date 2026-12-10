"""I-03 — XENO codec E=0 / degenerate-bucket edge cases.

Feeds degenerate BF16 blocks (few/one distinct symbol, all-zero, constant) through
xeno_py.compress_bf16 and asserts: (a) no crash, (b) bit-exact roundtrip,
(c) reports compressed size + ratio so the degenerate cost is measured, not assumed.
Ground rule: a verdict is only TRUE if the roundtrip is bit-exact on real output.
"""
import sys, time
import numpy as np
sys.path.insert(0, r"C:\Users\Yuri\Documents\xeno-repos\xenocodec")
import xeno_py

BLK = xeno_py.v7.BLK  # 16384 uint16 elements per block


def roundtrip(raw_u16):
    """Compress then decompress; return (n_raw_bytes, n_comp_bytes, bit_exact, t_comp, t_decomp)."""
    raw = np.ascontiguousarray(raw_u16, dtype=np.uint16)
    n = raw.size
    t0 = time.perf_counter()
    payload, off = xeno_py.compress_bf16(raw)
    t1 = time.perf_counter()
    back = xeno_py.decompress_bf16(payload, off, n)
    t2 = time.perf_counter()
    exact = np.array_equal(back[:n], raw)
    return raw.nbytes, len(payload) + len(off), bool(exact), t1 - t0, t2 - t1


CASES = {
    "all_zeros (E=1 symbol)":        np.zeros(BLK * 2, dtype=np.uint16),
    "all_0x3F80 (const 1.0)":        np.full(BLK * 2, 0x3F80, dtype=np.uint16),
    "two_symbols (E=2)":             np.tile([0x0000, 0x3F80], BLK),
    "single_symbol_block (E=1 blk)": np.full(BLK, 0x3F80, dtype=np.uint16),
    "near_uniform (E=16 flat)":      np.arange(BLK * 2, dtype=np.uint16) % 16,
    "random_control (E~16 dense)":   np.random.default_rng(7).integers(0, 65536, BLK * 2, dtype=np.uint16),
}

print(f"{'case':32s} {'raw':>9s} {'comp':>9s} {'ratio':>7s} {'exact':>6s} {'cmp_ms':>8s}")
all_exact = True
for name, arr in CASES.items():
    try:
        rb, cb, exact, tc, td = roundtrip(arr)
        all_exact &= exact
        print(f"{name:32s} {rb:9d} {cb:9d} {cb/rb:7.4f} {str(exact):>6s} {tc*1e3:8.2f}")
    except Exception as e:  # noqa: BLE001
        all_exact = False
        print(f"{name:32s} CRASH: {type(e).__name__}: {e}")

print()
print("VERDICT:", "ALL DEGENERATE CASES BIT-EXACT, NO CRASH" if all_exact else "FAILURE — at least one case wrong/crashed")
sys.exit(0 if all_exact else 1)