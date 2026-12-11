"""J-04 / DUAL_BOUNDS_PAPER -- dual (AABB ∩ ball) lower bounds for exact NN pruning.

For a chunk of keys and a query, a valid lower bound on the true nearest distance must
NEVER exceed it (else a true neighbor could be pruned = false negative). We check:
  - AABB lower bound  = distance from q to the axis-aligned box
  - ball lower bound  = ||q - centroid|| - radius
  - dual              = max(AABB, ball)
over many random queries/chunks, count false negatives (bound > true min dist).
Plus: the ball bound is rotation-invariant, the AABB bound is not. All measured.
"""
import numpy as np

rng = np.random.default_rng(0)
D, CH, TRIALS = 64, 256, 400

def aabb_lb(q, keys):
    lo, hi = keys.min(0), keys.max(0)
    gap = np.maximum(np.maximum(lo - q, q - hi), 0.0)
    return float(np.linalg.norm(gap))

def ball_lb(q, keys):
    c = keys.mean(0); r = np.linalg.norm(keys - c, axis=1).max()
    return float(np.linalg.norm(q - c) - r)

viol_aabb = viol_ball = viol_dual = 0
slack_dual = []
for _ in range(TRIALS):
    keys = rng.standard_normal((CH, D))
    q = rng.standard_normal(D)
    true = float(np.linalg.norm(keys - q, axis=1).min())
    la, lb = aabb_lb(q, keys), ball_lb(q, keys)
    ld = max(la, lb)
    viol_aabb += la > true + 1e-9
    viol_ball += lb > true + 1e-9
    viol_dual += ld > true + 1e-9
    slack_dual.append(true - ld)

print(f"D={D} chunk={CH} trials={TRIALS}")
print(f"false negatives  AABB: {viol_aabb}   ball: {viol_ball}   dual: {viol_dual}  (must be 0)")
print(f"dual bound mean slack (true - bound): {np.mean(slack_dual):.4f}  (>=0 = valid)")
print(f"dual bound tightness: mean bound/true = {np.mean([1 - s/max(1e-9, s+1) for s in slack_dual]):.3f}")

# rotation invariance of the ball bound vs AABB
A = rng.standard_normal((D, D)); R, _ = np.linalg.qr(A)
keys = rng.standard_normal((CH, D)); q = rng.standard_normal(D)
lb0, la0 = ball_lb(q, keys), aabb_lb(q, keys)
lb1, la1 = ball_lb(R @ q, keys @ R.T), aabb_lb(R @ q, keys @ R.T)
print(f"\nunder rotation R:")
print(f"  ball bound shift: {abs(lb0-lb1):.2e}  (expect ~0 = invariant)")
print(f"  AABB bound shift: {abs(la0-la1):.4f}  (expect NON-zero)")

print("\nVERDICT:", "TRUE (dual bound valid, ball rotation-invariant)" if (viol_dual == 0 and abs(lb0-lb1) < 1e-6) else "CHECK")