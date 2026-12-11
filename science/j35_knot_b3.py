"""J-35 / XENO-KNOT-B3 -- Fibonacci anyon B3 braiding, power-trace invariants, T-gate approx.

Three Fibonacci anyons -> 2D fusion space (SU(2)-like). F and R matrices from the golden
ratio phi. Braid generators sigma1 = R, sigma2 = F R F^-1.
Verify:
  (a) power traces Tr(U^m) are conjugacy invariants (basis-change invariant);
  (b) different braids generally have different spectra;
  (c) long braid words approximate the T-gate (fidelity rises with braid length, random search).
All measured -- this is the measurable core, not the full paper compiler.
"""
import numpy as np

phi = (1 + np.sqrt(5)) / 2
F = np.array([[1 / phi, 1 / np.sqrt(phi)], [1 / np.sqrt(phi), -1 / phi]], dtype=complex)
R = np.diag([np.exp(-4j * np.pi / 5), np.exp(3j * np.pi / 5)])
s1 = R
s2 = F @ R @ F.conj().T
gens = [s1, s2, s1.conj().T, s2.conj().T]

def braid(n, rng):
    U = np.eye(2, dtype=complex)
    for _ in range(n):
        U = U @ gens[rng.integers(4)]
    return U

def ptraces(U, mmax=3):
    return np.array([np.trace(np.linalg.matrix_power(U, m)) for m in range(1, mmax + 1)])

rng = np.random.default_rng(0)
# (a) conjugacy invariance
U = braid(10, rng)
A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
G, _ = np.linalg.qr(A)                     # random unitary
V = G @ U @ G.conj().T
d = np.abs(ptraces(U) - ptraces(V)).max()
print(f"(a) power-trace conjugacy invariance: max|Tr(U^m)-Tr(V^m)| = {d:.2e}  (expect ~0)")

# (b) distinct braids -> distinct spectra
specs = {}
for _ in range(2000):
    Ub = braid(8, rng)
    key = tuple(np.round(ptraces(Ub), 3))
    specs[key] = specs.get(key, 0) + 1
print(f"(b) 2000 random length-8 braids -> {len(specs)} distinct power-trace spectra")

# (c) T-gate approximation: fidelity vs braid length (random search)
T = np.diag([np.exp(-1j * np.pi / 8), np.exp(1j * np.pi / 8)])   # T in SU(2)
def fid(U):
    Us = U / np.sqrt(np.linalg.det(U))          # normalise to SU(2)
    return float(abs(np.trace(T.conj().T @ Us)) ** 2 / 4)
print(f"(c) best T-gate fidelity by braid length (random search):")
for L in [4, 8, 12, 16, 20, 24]:
    best = max(fid(braid(L, rng)) for _ in range(40000))
    print(f"    L={L:2d}: best fidelity = {best:.6f}")
print("\nNote: exact 0.998986 at L=24 (paper) needs its compiler; random search shows the trend only.")