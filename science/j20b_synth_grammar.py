"""J-20b / Program-Synth grammar scaling -- semantic dedup as the pruning engine.

Same enumerate-and-prune synthesizer as J-20, but with a richer grammar {+,-,*,max,min}
and a piecewise target, measuring the DEDUP RATIO: raw operator combinations tried vs
unique value-signatures kept. That ratio is what makes synthesis scale (or not).
Each pool entry keeps its callable next to its printed form, so the final check is exact.
"""
import itertools

pts = [(a, b) for a in range(4) for b in range(4)]
target_fn = lambda a, b: max(a * a + b, a + b * b)
target = tuple(target_fn(a, b) for a, b in pts)

OPS = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y),
       ("*", lambda x, y: x * y), ("max", lambda x, y: max(x, y)),
       ("min", lambda x, y: min(x, y))]

# signature -> (printed expr, callable)
seed = [("a", lambda a, b: a), ("b", lambda a, b: b),
        ("0", lambda a, b: 0), ("1", lambda a, b: 1)]
by_sig = {tuple(f(a, b) for a, b in pts): (name, f) for name, f in seed}

MAX_POOL = 20000
found = None
raw_total = unique_total = 0
for depth in range(1, 4):
    items = list(by_sig.items())
    new = {}
    raw = 0
    for (s1, (e1, f1)), (s2, (e2, f2)) in itertools.product(items, items):
        for op, fn in OPS:
            raw += 1
            sig = tuple(fn(x, y) for x, y in zip(s1, s2))
            expr = f"{op}({e1}, {e2})"
            g = (lambda x, y, fn=fn, f1=f1, f2=f2: fn(f1(x, y), f2(x, y)))
            if sig == target:
                found = (expr, g)
                break
            if sig not in by_sig and sig not in new and len(new) < MAX_POOL:
                new[sig] = (expr, g)
        if found:
            break
    by_sig.update(new)
    raw_total += raw
    unique_total += len(new)
    print(f"depth {depth}: raw combos={raw:8d}  new unique sigs={len(new):6d}  "
          f"dedup ratio={raw/max(len(new),1):6.1f}x  pool={len(by_sig)}")
    if found:
        break

print(f"\ntotal raw={raw_total}  unique kept={unique_total}  "
      f"overall dedup={raw_total/max(unique_total,1):.1f}x")
if found:
    expr, g = found
    ok = all(g(a, b) == target_fn(a, b) for a, b in pts)
    print(f"synthesized: {expr}")
    print(f"matches all examples: {ok}  (may differ from max(a*a+b, a+b*b): synthesis ambiguity)")
else:
    print("synthesized: none within depth 3")
print("VERDICT:", "TRUE (synthesized with semantic dedup)" if found else "not found within depth 3")
