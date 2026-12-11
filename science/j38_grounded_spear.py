"""J-38 / GROUNDED-SPEAR-V1200 -- exact closed forms vs brute force.

Locally verifiable pieces of the paper, each measured:
  Th.8  E8 roots are a 4-design: sum r r^T = 60 I8 (exactly 240 roots)
  BT31  Conway-Sloane E8 fast decoder vs brute-force nearest lattice point
  Th.5  Cardano 3x3 eigenvalues vs LAPACK over 100k matrices (max residual)
  Th.4  1D Wasserstein-1 closed form vs exact sorted coupling
  Th.3  Gabor gradient sup-norm <= sqrt(2 gamma/e) + omega
  Sec4  hybrid swing-up/catch controller on the inverted pendulum
"""
import itertools
import numpy as np

rng = np.random.default_rng(0)

# ---------- E8 roots: 240 vectors of norm^2 = 2 ----------
roots = []
for i, j in itertools.combinations(range(8), 2):
    for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        r = np.zeros(8); r[i], r[j] = si, sj; roots.append(r)
for s in itertools.product((0.5, -0.5), repeat=8):
    if sum(v < 0 for v in s) % 2 == 0:
        roots.append(np.array(s))
R = np.array(roots)
print(f"E8 roots: {len(R)} (expect 240), all norm^2=2: {np.allclose((R**2).sum(1), 2)}")

# Th.8 : sum r r^T = 60 I8
M = R.T @ R
dev = np.abs(M - 60 * np.eye(8)).max()
print(f"Th.8  max |sum r r^T - 60 I8| = {dev:.2e}  -> {'EXACT' if dev < 1e-12 else 'FAIL'}")


# ---------- E8 decoder: fast vs brute ----------
def project_d8(x):
    y = np.round(x)
    if int(y.sum()) % 2 != 0:
        d = x - y
        i = int(np.argmax(np.abs(d)))
        y[i] += 1.0 if d[i] > 0 else -1.0
    return y


def project_e8_fast(x):
    z0 = project_d8(x)
    z1 = project_d8(x - 0.5) + 0.5
    return z0 if ((x - z0) ** 2).sum() <= ((x - z1) ** 2).sum() else z1


idx = np.indices((5,) * 8).reshape(8, -1).T.astype(float) - 2.0   # [-2,2]^8
lattice = np.vstack([idx[idx.sum(1) % 2 == 0],                       # D8  (even ints)
                     idx[idx.sum(1) % 2 == 0] + 0.5])                # D8 + 1/2
for k in range(3):
    q = rng.uniform(-1, 1, 8)
    fast = project_e8_fast(q)
    d_fast = np.linalg.norm(q - fast)
    d_brute = np.linalg.norm(q - lattice, axis=1).min()
    in_e8 = np.linalg.norm(lattice - fast, axis=1).min() < 1e-9
    print(f"E8 decode q#{k}: fast={d_fast:.6f}  brute={d_brute:.6f}  match={abs(d_fast-d_brute)<1e-9}  fast point in E8={in_e8}")

# ---------- Th.5 Cardano vs LAPACK ----------
A = rng.standard_normal((100_000, 3, 3))
A = 0.5 * (A + np.transpose(A, (0, 2, 1)))
A[0] = np.eye(3)        # degenerate case
A[1] = np.zeros((3, 3))
q = np.trace(A, axis1=1, axis2=2) / 3
B = A - q[:, None, None] * np.eye(3)
p = np.sqrt((B**2).sum((1, 2)) / 6)
detB = np.linalg.det(B)
cos3phi = np.clip(detB / (2 * p**3 + 1e-300), -1, 1)
phi = np.arccos(cos3phi) / 3
l1 = q + 2 * p * np.cos(phi)
l3 = q + 2 * p * np.cos(phi + 2 * np.pi / 3)
l2 = 3 * q - l1 - l3
mine = np.sort(np.stack([l1, l2, l3], 1), 1)
ref = np.linalg.eigvalsh(A)
maxerr = np.abs(mine - ref).max()
print(f"Th.5  Cardano vs LAPACK over 100k sym 3x3: max |dlambda| = {maxerr:.2e}")

# ---------- Th.4 Wasserstein-1: closed form vs exact coupling ----------
D = 1000
x = np.sort(rng.uniform(0, 1, D)); y = np.sort(rng.uniform(0, 1, D))
s = np.sort(np.concatenate([x, y]))
Fx = np.searchsorted(x, s, 'right') / D
Fy = np.searchsorted(y, s, 'right') / D
w_formula = (np.abs(Fx - Fy)[:-1] * np.diff(s)).sum()   # exact int |F_mu - F_nu| dx
w_sorted = np.abs(x - y).mean()                          # exact 1D coupling
print(f"Th.4  W1 closed form={w_formula:.12f}  exact sorted coupling={w_sorted:.12f}  diff={abs(w_formula-w_sorted):.2e}")

# ---------- Th.3 Gabor Lipschitz bound ----------
gamma, omega = 1.0, 5.0
gx, gy = np.meshgrid(np.linspace(-4, 4, 1200), np.linspace(-4, 4, 1200))
g = np.exp(-gamma * (gx**2 + gy**2)) * np.cos(omega * gx)
gx_grad = np.gradient(g, 8 / 1199, axis=1)
gy_grad = np.gradient(g, 8 / 1199, axis=0)
measured = np.sqrt(gx_grad**2 + gy_grad**2).max()
bound = np.sqrt(2 * gamma / np.e) + omega
print(f"Th.3  measured sup||grad g|| = {measured:.4f}  bound = {bound:.4f}  holds={measured <= bound + 1e-3}")

# ---------- Sec.4 inverted pendulum ----------
def sim(controller, th0, thd0=0.0, T=20.0, dt=1e-3):
    th, thd = th0, thd0
    def f(s, u):
        return np.array([s[1], 6 * np.sin(s[0]) + 4 * u])
    traj = []
    for _ in range(int(T / dt)):
        u = controller(th, thd)
        k1 = f((th, thd), u)
        k2 = f((th + dt/2*k1[0], thd + dt/2*k1[1]), u)
        k3 = f((th + dt/2*k2[0], thd + dt/2*k2[1]), u)
        k4 = f((th + dt*k3[0], thd + dt*k3[1]), u)
        th += dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        thd += dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        traj.append((th, thd))
    return np.array(traj)

def catch_proof(th, thd):          # the law used in the LaSalle proof
    return float(np.clip(-(3.0*np.sin(th) + 1.6*thd), -2, 2))

def hybrid_paper(th, thd):          # the law the algorithm section states
    s, c = np.sin(th), np.cos(th)
    E_err = 0.5*thd*thd + 6*(1 - c) - 12
    w = 1/(1 + np.exp(np.clip(-10.1786*(c - 0.70), -20, 20)))
    u_swing = -4.3278*thd*E_err*c
    u_catch = -(1.7222*s + 8.0402*thd)
    return float(np.clip((1-w)*u_swing + w*u_catch, -2, 2))

for name, ctrl, x0 in (("proof catch", catch_proof, 0.3),
                      ("hybrid paper", hybrid_paper, np.pi),
                      ("hybrid paper", hybrid_paper, np.pi - 0.4)):
    tr = sim(ctrl, x0)
    thf = (tr[-1, 0] + np.pi) % (2*np.pi) - np.pi
    print(f"pend {name:12s} from {x0:.2f}: final theta={thf:+.4f}  theta_dot={tr[-1,1]:+.4f}  "
          f"|u|max={max(abs(ctrl(a,b)) for a,b in tr[::100]):.2f}")
