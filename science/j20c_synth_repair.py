"""J-20c / Program-Synth as an auto-repairer: fill a function hole from its tests.

A function body is a hole `???`; tests are (a, b) -> expected examples. The
synthesizer enumerates expressions over the inputs with {+,-,*,max,min}, keeps a
signature-deduped pool, and returns the first expression whose outputs match every
test. Then it CHECKS GENERALIZATION on an unseen grid -- a repair that fits but does
not generalize is not a repair.
"""
import itertools

OPS = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y),
       ("*", lambda x, y: x * y), ("max", lambda x, y: max(x, y)),
       ("min", lambda x, y: min(x, y))]
SEEDS = [("a", lambda a, b: a), ("b", lambda a, b: b),
         ("0", lambda a, b: 0), ("1", lambda a, b: 1)]


def synthesize(tests, max_depth=3, max_pool=20000):
    """tests: list of (a, b, expected). Returns (expr, fn) or None."""
    target = tuple(t for _, _, t in tests)
    sig = lambda f: tuple(f(a, b) for a, b, _ in tests)
    by_sig = {sig(f): (name, f) for name, f in SEEDS}
    for _ in range(max_depth):
        items = list(by_sig.items())
        new = {}
        for (s1, (e1, f1)), (s2, (e2, f2)) in itertools.product(items, items):
            for op, fn in OPS:
                s = tuple(fn(x, y) for x, y in zip(s1, s2))
                if s == target:
                    g = (lambda x, y, fn=fn, f1=f1, f2=f2: fn(f1(x, y), f2(x, y)))
                    return f"{op}({e1}, {e2})", g
                if s not in by_sig and s not in new and len(new) < max_pool:
                    new[s] = (f"{op}({e1}, {e2})",
                              lambda x, y, fn=fn, f1=f1, f2=f2: fn(f1(x, y), f2(x, y)))
        by_sig.update(new)
    return None


# the hole: a function we know is wrong/missing, plus its tests
def max_gap(a, b):
    return None  # ??? -- to be repaired


train = [(a, b, max(a, 0) + max(b, 0)) for a in range(-3, 4) for b in range(-3, 4)]
res = synthesize(train)
print(f"tests: {len(train)}  synthesized: {res[0] if res else None}")
assert res, "no repair found"
_, fn = res

fits = all(fn(a, b) == t for a, b, t in train)
# generalization: unseen half-integer grid, compared to the SPEC (not the examples)
held = [(a / 2, b / 2) for a in range(-5, 6) for b in range(-5, 6)]
gen = all(fn(a, b) == max(a, 0) + max(b, 0) for a, b in held)
print(f"fits all tests: {fits}  generalizes to {len(held)} unseen points: {gen}")
print("VERDICT:", "TRUE (hole repaired from tests, and it generalizes)" if fits and gen else "repair overfits")
