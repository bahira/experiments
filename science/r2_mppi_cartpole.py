"""R-2 -- MPPI control on CartPole swing-up (Paper 4 experimental seed).

Swing the pole up from hanging (theta=pi) to upright (theta=0) with a cart force.
MPPI: sample K control sequences over a horizon H, roll out the true dynamics, weight
by exp(-cost/lambda), average -> the control mean, applied receding-horizon.
Baseline: random controls. Reward = mean cos(theta) (1 = upright). Fully measured.
"""
import numpy as np

g, mc, mp, l, fm, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
TM = mc + mp

def step(state, u):
    x, xd, th, thd = state
    u = np.clip(u, -fm, fm)
    temp = (u + mp*l*thd*thd*np.sin(th)) / TM
    thacc = (g*np.sin(th) - np.cos(th)*temp) / (l*(4/3 - mp*np.cos(th)**2/TM))
    xacc = temp - mp*l*thacc*np.cos(th)/TM
    return np.array([x+tau*xd, xd+tau*xacc, th+tau*thd, thd+tau*thacc])

def rollout_cost(state, U, noise):
    """U: [H], noise: [K,H] -> costs [K], applies noise around U, sums cost over horizon."""
    K, H = noise.shape
    s = np.tile(state, (K, 1)).astype(np.float64)
    cost = np.zeros(K)
    for t in range(H):
        u = U[t] + noise[:, t]
        for k in range(K):
            s[k] = step(s[k], u[k])
        th = s[:, 2]; thd = s[:, 3]
        # energy-shaping for swing-up: drive the pendulum energy Ed to the upright-rest energy (-g/l)
        Ed = 0.5*thd*thd - (g/l)*np.cos(th)
        cost += (Ed + g/l)**2 + 0.01*s[:, 0]**2 + 0.001*u**2
    return cost

def run_mppi(episodes=200, H=100, K=400, lam=0.5, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    state = np.array([0.0, 0.0, np.pi + 0.1, 0.0])   # slightly off the hanging equilibrium (else sin(pi)=0, no torque)
    U = np.zeros(H)
    rewards = []
    for ep in range(episodes):
        noise = rng.normal(0, sigma, (K, H))
        costs = rollout_cost(state, U, noise)
        w = np.exp(-(costs - costs.min())/lam); w /= w.sum()
        U = (w[:, None] * (U[None, :] + noise)).sum(0)   # weighted average control
        u0 = U[0]
        state = step(state, u0)
        U = np.append(U[1:], U[-1])                       # shift horizon
        rewards.append(np.cos(state[2]))
        if abs(state[0]) > 3 or abs(state[3]) > 30:       # reset if blown up
            state = np.array([0.0, 0.0, np.pi + 0.1, 0.0]); U = np.zeros(H)
    return np.array(rewards)

def run_random(steps=250*80, seed=0):
    rng = np.random.default_rng(seed)
    state = np.array([0.0, 0.0, np.pi + 0.1, 0.0]); rewards = []
    for _ in range(steps):
        state = step(state, rng.uniform(-fm, fm))
        rewards.append(np.cos(state[2]))
    return np.array(rewards)

rm = run_mppi()
rr = run_random()
# steady-state reward (last third) = has it swung up and stayed?
ss = rm[len(rm)//3*2:]
print(f"MPPI   mean reward (all) = {rm.mean():+.3f}   steady-state (last 1/3) = {ss.mean():+.3f}")
print(f"Random mean reward      = {rr.mean():+.3f}")
print(f"final |theta| MPPI = {np.arccos(np.clip(ss.mean(),-1,1)):.3f} rad ({np.degrees(np.arccos(np.clip(ss.mean(),-1,1))):.1f} deg from upright)")
print(f"\nVERDICT: MPPI {'swings up (steady reward > 0.8)' if ss.mean() > 0.8 else 'partially controls'} vs random {rr.mean():+.3f}")
print(f"improvement: {ss.mean()-rr.mean():+.3f} reward over random")

print("\n=== sweep: does more compute help? (K rollouts, steady-state reward) ===")
for K in (100, 400, 800):
    r = run_mppi(K=K)
    s_ = r[len(r)//3*2:]
    print(f"K={K:4d}: steady-state reward = {s_.mean():+.3f}   (whole-run mean {r.mean():+.3f})")