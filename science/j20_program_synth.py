"""J-20 / Program-Synth -- enumerate-and-prune synthesis from I/O examples.

Given input/output examples for a hidden 2-input function, synthesize an expression
over {a,b,0,1} with {+,-,*} by enumerating expression trees and pruning equivalent
programs (dedupe by their value-vector on the examples). Measure: found program, number
of unique candidates explored. This is the classic semantic-dedup synthesizer.
"""
import itertools

rng_ex = [(a, b) for a in range(5) for b in range(5)]
target_fn = lambda a, b: a * a + b
target = tuple(target_fn(a, b) for a, b in rng_ex)

def vals(env_fn):
    return tuple(env_fn(a, b) for a, b in rng_ex)

# seed pool: expression string -> value tuple
pool = {
    "a": vals(lambda a, b: a),
    "b": vals(lambda a, b: b),
    "0": vals(lambda a, b: 0),
    "1": vals(lambda a, b: 1),
}
by_sig = {v: k for k, v in pool.items()}   # signature -> representative expr
found = None
explored = len(by_sig)

for depth in range(1, 4):
    items = list(by_sig.items())            # (sig, expr)
    new = {}
    for (s1, e1), (s2, e2) in itertools.product(items, items):
        for op, fn in (("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y)):
            sig = tuple(fn(x, y) for x, y in zip(s1, s2))
            if sig == target:
                found = f"({e1} {op} {e2})"; break
            if sig not in by_sig and sig not in new:
                new[sig] = f"({e1} {op} {e2})"
        if found: break
    by_sig.update(new)
    explored = len(by_sig)
    if found: break

print(f"examples: {len(rng_ex)}  target: a*a+b")
print(f"unique candidate programs explored: {explored}")
print(f"synthesized: {found}")
if found:
    chk = all(eval(found, {}, {"a": a, "b": b}) == target_fn(a, b) for a, b in rng_ex)
    print(f"matches all examples: {chk}")
print("VERDICT:", "TRUE (program synthesized, fits all examples)" if found else "not found within depth 3")