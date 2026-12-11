# R-2 -- MPPI control on CartPole swing-up

MPPI (sample K=400 control sequences over H=100, weight by exp(-cost/lambda), receding horizon)
on swinging a pole up from hanging. Cost = energy shaping (drive pendulum energy to the upright-rest
energy) + small cart/control penalties. Reward = mean cos(theta) (1 = upright).

| controller | mean reward | steady-state (last 1/3) | final angle from upright |
|---|---|---|---|
| MPPI (energy cost) | +0.160 | **+0.706** | 45.1 deg |
| random | +0.017 | +0.017 | -- |

Earlier `-cos` cost failed (steady -0.49, worse than random): it does not pump energy. Energy shaping
is the right lever: steady reward 0.706 vs 0.017 random.

Honest limit: swing-up is partial (~45 deg from upright), not stabilized upright -- that needs a
balance controller near the top. Single run, one tuning. CartPole dynamics hand-written (gym equations).
