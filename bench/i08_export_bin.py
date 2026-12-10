"""Export the real extracted Q,K,V as raw little-endian float32 .bin for the XPv4 harness.

Layout matches xp_d128_gqa.c: K_fp32[t*D + d], D=128, one vector per token.
Takes the first 128 columns (head pair 0) of each [T, 256] array.
File order: K [T,128], then V [T,128], then Q [T,128]  (concatenated, float32 LE).
"""
import numpy as np, os

d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "i08_qkv_L0_H2x128_T4096.npz"))
K = np.ascontiguousarray(d["k"][:, :128], dtype="<f4")
V = np.ascontiguousarray(d["v"][:, :128], dtype="<f4")
Q = np.ascontiguousarray(d["q"][:, :128], dtype="<f4")
T = K.shape[0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "i08_qkv_D128_T4096.bin")
with open(out, "wb") as f:
    f.write(K.tobytes()); f.write(V.tobytes()); f.write(Q.tobytes())
print(f"T={T} D=128  wrote {out}  ({os.path.getsize(out)} bytes = 3 x {T} x 128 x 4)")
# verify roundtrip of the bin
raw = np.fromfile(out, dtype="<f4")
assert raw.size == 3 * T * 128
assert np.array_equal(raw[:T*128].reshape(T,128), K)
assert np.array_equal(raw[T*128:2*T*128].reshape(T,128), V)
assert np.array_equal(raw[2*T*128:].reshape(T,128), Q)
print("bin verified: K,V,Q roundtrip exact")