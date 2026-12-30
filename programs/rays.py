#!/usr/bin/env python3
"""Exact checks for "A curved bound for holographic entropies ..." (integers and fractions only, Python 3.9 or newer, no packages).

Order of the five numbers: x1 = I(A:D|BE), x2 = I(A:D|CE), x3 = I(A:D|BCE), y = I(B:C|E), xE = I(A:D|E).
 1. the star graphs of Table 2; 2. a contraction map for xE <= x1 + x2 + y, and every star graph with weights 0..3;
 3. the decomposition in the proof of Theorem 2, on a grid of rational points; 4. the dual statement on a grid of weights;
 5. the entropy vector that obeys strong subadditivity and monogamy but not the bound; the two classical bits.
Each part has controls: wrong versions that must be rejected."""
import itertools, math, sys
from fractions import Fraction as F
PARTIES = 'ABCDEO'
failed = []
def check(name, ok):
    print(('ok    ' if ok else 'FAIL  ') + name)
    if not ok: failed.append(name)
def control(name, rejected): check('control rejected: ' + name, rejected)

def cmi(S, a, b, k): return S(a + k) + S(b + k) - S(k) - S(a + b + k)
def five(S): return (cmi(S, 'A', 'D', 'BE'), cmi(S, 'A', 'D', 'CE'), cmi(S, 'A', 'D', 'BCE'), cmi(S, 'B', 'C', 'E'), cmi(S, 'A', 'D', 'E'))
def star(weights):
    w = dict(zip(PARTIES, weights)); total = sum(weights)
    return lambda X: min(sum(w[p] for p in X), total - sum(w[p] for p in X))

# 1. star graphs
TABLE = [((1, 2, 1, 1, 0, 1), (2, 0, 0, 0, 0)), ((1, 1, 2, 1, 0, 1), (0, 2, 0, 0, 0)), ((1, 1, 1, 1, 0, 2), (0, 0, 2, 0, 0)),
         ((0, 1, 1, 0, 0, 0), (0, 0, 0, 2, 0)), ((1, 1, 1, 1, 2, 0), (0, 0, 0, 2, 2)),
         ((1, 0, 1, 1, 1, 0), (2, 0, 0, 0, 2)), ((1, 1, 0, 1, 1, 0), (0, 2, 0, 0, 2))]
for w, v in TABLE: check('star graph %s gives %s' % (w, v), five(star(w)) == v)
control('star graph (1,1,1,1,0,1) as a multiple of the first ray', five(star((1, 1, 1, 1, 0, 1)))[1:] != (0, 0, 0, 0))

# 2. static law
def expand(terms):
    c = {}
    for sign, a, b, k in terms:
        for X, t in ((a + k, 1), (b + k, 1), (k, -1), (a + b + k, -1)):
            X = ''.join(sorted(X)); c[X] = c.get(X, 0) + sign * t
    return {X: t for X, t in c.items() if t}
def contraction(c):
    left = [X for X, t in c.items() for _ in range(t) if t > 0]; right = [X for X, t in c.items() for _ in range(-t) if t < 0]
    V = list(itertools.product((0, 1), repeat=len(left))); W = list(itertools.product((0, 1), repeat=len(right)))
    dist = lambda a, b: sum(p != q for p, q in zip(a, b))
    fixed = {p: (tuple(int(p in X) for X in left), tuple(int(p in X) for X in right)) for p in PARTIES}
    if any(dist(fixed[p][1], fixed[q][1]) > dist(fixed[p][0], fixed[q][0]) for p in PARTIES for q in PARTIES): return False
    dom = {v: W for v in V}; f = {}
    for a, b in fixed.values(): dom[a] = [b]
    def extend():
        if len(f) == len(V): return True
        v = min((u for u in V if u not in f), key=lambda u: len(dom[u]))
        for r in dom[v]:
            f[v] = r; saved = {}; ok = True
            for u in V:
                if u in f: continue
                new = [s for s in dom[u] if dist(s, r) <= dist(u, v)]
                if len(new) < len(dom[u]): saved[u] = dom[u]; dom[u] = new
                if not new: ok = False; break
            if ok and extend(): return True
            dom.update(saved); del f[v]
        return False
    return extend() and all(dist(f[u], f[v]) <= dist(u, v) for u in V for v in V) and all(f[a] == b for a, b in fixed.values())
STATIC = [(1, 'A', 'D', 'BE'), (1, 'A', 'D', 'CE'), (1, 'B', 'C', 'E'), (-1, 'A', 'D', 'E')]
c = expand(STATIC)
check('x1 + x2 + y - xE has five terms on each side, all with coefficient one', sorted(c.values()) == [-1] * 5 + [1] * 5)
check('contraction map for x1 + x2 + y - xE >= 0', contraction(c))
control('the opposite inequality', not contraction({X: -t for X, t in c.items()}))
v = five(star((1, 1, 1, 1, 2, 0))); control('the same without y, by the fifth star graph', v[0] + v[1] - v[4] < 0)
vectors = {five(star(w)) for w in itertools.product(range(4), repeat=6)}
check('%d vectors of star graphs with weights 0..3 obey x >= 0 and xE <= x1 + x2 + y' % len(vectors), all(min(v) >= 0 and v[4] <= v[0] + v[1] + v[3] for v in vectors))
control('xE <= x1 + x2 for these graphs', any(v[4] > v[0] + v[1] for v in vectors))

# 3. the cone. Points are given by p with x_i = p_i^2, so that the bound is rational
bound = lambda p, y: sum(p) ** 2 + y
def inside(v, p):  # v = (x1,x2,x3,y,xE), x_i = p_i^2
    assert all(v[i] == p[i] ** 2 for i in range(3)); return min(v) >= 0 and v[4] <= bound(p, v[3])
def decompose(v, p):
    """v as a combination with coefficients >= 0 of e1, e2, e3, ey, (0,0,0,1,1) and the curved ray of p; None if the proof does not apply"""
    y, xE = v[3], v[4]; g = sum(p) ** 2; s = min(y, xE); th = xE - s
    if th > g or min(v) < 0: return None
    t = th / g if g else F(0)
    co = [((F(1), 0, 0, 0, 0), (1 - t) * v[0]), ((0, F(1), 0, 0, 0), (1 - t) * v[1]), ((0, 0, F(1), 0, 0), (1 - t) * v[2]),
          ((0, 0, 0, F(1), 0), y - s), ((0, 0, 0, F(1), F(1)), s), ((v[0], v[1], v[2], F(0), g), t)]
    assert all(k >= 0 for _, k in co)
    return tuple(sum(k * r[i] for r, k in co) for i in range(5)) == tuple(v)
grid = [F(0), F(1, 3), F(1), F(5, 2)]; n_in = n_out = 0; good = True
for p in itertools.product(grid, repeat=3):
    for y in (F(0), F(2, 7), F(3)):
        for q in (F(0), F(1, 5), F(9, 10), F(1), F(101, 100), F(2)):
            v = tuple(a * a for a in p) + (y, q * bound(p, y)); isin = inside(v, p); d = decompose(v, p)
            good &= (d is True) if isin else (d is None); n_in += isin; n_out += not isin
check('decomposition of %d points inside; %d points outside are refused' % (n_in, n_out), good and n_in > 500 and n_out > 200)
sup = True
for p in itertools.product(grid[1:], repeat=3):
    for q in itertools.product(grid, repeat=3):   # g(x + x') >= g(x) + g(x'), equality only for proportional p, q (squares, exact comparison)
        cross = [((p[i] * p[j] + q[i] * q[j]) ** 2, (p[i] ** 2 + q[i] ** 2) * (p[j] ** 2 + q[j] ** 2)) for i, j in ((0, 1), (0, 2), (1, 2))]
        prop = all(p[i] * q[j] == p[j] * q[i] for i, j in ((0, 1), (0, 2), (1, 2)))
        sup &= all(a <= b for a, b in cross) and (all(a == b for a, b in cross) == prop)
check('superadditivity, with equality only for proportional points', sup)
curved = (F(1), F(1), F(1), F(0), F(9))
control('static law on the curved ray p = (1,1,1)', curved[4] > curved[0] + curved[1] + curved[3])
control('point (1,1,1,0,10)', not inside((F(1), F(1), F(1), F(0), F(10)), (F(1),) * 3))

# 4. dual statement
def valid(l, mu): return min(l) > 0 and sum(1 / a for a in l) <= 1 and mu >= 1
def value(l, mu, v): return sum(a * b for a, b in zip(l, v)) + mu * v[3] - v[4]
W = [F(-1), F(0), F(1), F(2), F(27, 10), F(3), F(6), F(10)]; ok = True; count = [0, 0]
rays = [five(star(w)) for w, _ in TABLE]
for l in itertools.product(W, repeat=3):
    for mu in (F(0), F(9, 10), F(1), F(2)):
        ps = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] + list(itertools.product((F(1), F(2), F(5)), repeat=3)) + ([tuple(1 / a for a in l)] if min(l) > 0 else [])
        curves = [tuple(F(a) ** 2 for a in p) + (F(0), F(sum(p)) ** 2) for p in ps]
        low = min(value(l, mu, v) for v in rays + curves); ok &= (low >= 0) == valid(l, mu); count[valid(l, mu)] += 1
check('dual statement for %d valid and %d not valid sets of weights' % (count[1], count[0]), ok)
control('weights (2.7, 2.7, 2.7) with mu = 1', value((F(27, 10),) * 3, 1, curved) < 0)
check('weights (3, 3, 3) are sharp on the ray p = (1,1,1)', value((F(3),) * 3, 1, curved) == 0)

# 5. what does not give the bound
def chi(X):
    a, b, c, d = (int(t in X) for t in 'ABCD'); return a * d * (1 - b) * (1 - c) + a * b + a * c + d * b + d * c
def vector(factor):
    def S(X):
        X = frozenset(X)
        if 'O' in X: X = frozenset(PARTIES) - X
        return 100 + 10 * (len(X) - 1) - factor * chi(X) if 'E' in X else 10 * len(X)
    return S
def obeys(S):
    parts = [''.join(p for p, d in zip(PARTIES, dd) if d == i) for dd in itertools.product(range(4), repeat=6) for i in range(1, 4)]
    for i in range(0, len(parts), 3):
        a, b, k = parts[i:i + 3]
        if not a or not b: continue
        if S(a + k) + S(b + k) - S(k) - S(a + b + k) < 0: return False                                             # strong subadditivity
        if k and S(a + b) + S(b + k) + S(a + k) - S(a) - S(b) - S(k) - S(a + b + k) < 0: return False             # monogamy
    return True
check('a vector obeys all cases of SSA and MMI', obeys(vector(1)))
check('it has xE = 1 and x1 = x2 = x3 = y = 0', five(vector(1)) == (0, 0, 0, 0, 1))
control('the same vector with 11 chi in the place of chi', not obeys(vector(11)))
states = [(b & c, b, c, b | c) for b in (0, 1) for c in (0, 1)]   # A = B and C, D = B or C, for independent fair bits B, C; no E
def H(X):  # entropy as {count: number}: sum over values of -(m/4) log2(m/4); compare exactly through products m^m
    idx = ['ABCD'.index(p) for p in X if p in 'ABCD']; m = {}
    for s in states: m[tuple(s[i] for i in idx)] = m.get(tuple(s[i] for i in idx), 0) + 1
    return math.prod(k ** k for k in m.values())          # H = 2 - log2(product)/4
ratio = lambda a, b, k: F(H(k) * H(a + b + k), H(a + k) * H(b + k))   # I = log2(ratio)/4
r = [ratio('A', 'D', 'B'), ratio('A', 'D', 'C'), ratio('A', 'D', 'BC'), ratio('B', 'C', ''), ratio('A', 'D', '')]
check('two classical bits: x1 = x2 = x3 = y = 0 and xE > 0', r[:4] == [1, 1, 1, 1] and r[4] > 1)

print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
