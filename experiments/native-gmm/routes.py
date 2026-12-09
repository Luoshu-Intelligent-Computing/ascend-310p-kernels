"""Deterministic C0 workload. The singleton row family is outside fixed-R fits."""
from math import floor


SHAPES = [('routed13', 2048, 512, 256), ('routed2', 256, 2048, 256),
          ('shared13', 2048, 4096, 1), ('shared2', 2048, 2048, 1),
          ('synthetic2304', 2304, 2304, 128), ('control2048', 2048, 2048, 128)]


def counts(r, a, dist):
    if dist == 'half':
        return [r // 2] + counts(r - r // 2, a - 1, 'uniform')
    if dist == 'zipf':
        weights = [1 / i for i in range(1, a + 1)]
        shares = [(r-a) * w / sum(weights) for w in weights]
        ns = [1 + floor(x) for x in shares]
        for i in sorted(range(a), key=lambda i: shares[i] % 1, reverse=True)[:r-sum(ns)]:
            ns[i] += 1
        return ns
    return [r // a + (i < r % a) for i in range(a)]


def routes(g):
    for a in sorted({i for i in (1, 8, 16, 32, 64, 128, 256) if i <= g}, reverse=True):
        for r in (1024, 4096, a):
            dists = ['ones'] if r == a else ['uniform', 'half', 'zipf'] if a > 1 else ['uniform']
            for dist in dists:
                ns = counts(r, a, dist)
                for layout in (['prefix', 'spread'] if a < g else ['prefix']):
                    ids = (list(range(a)) if layout == 'prefix' else
                           [g//2] if a == 1 else [i*(g-1)//(a-1) for i in range(a)])
                    yield r, dist, layout, ids, ns
