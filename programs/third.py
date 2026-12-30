#!/usr/bin/env python3
"""Exact checks for Section 7 (the third coefficient of the area). Rational arithmetic, no packages.
1. the area density up to third order and the divergence identity behind a_3 = T_1 + T_2, at random rational jets;
2. the positive density: its form in the gradient v, and the polynomial Phi;
3. Phi > 0 on the set of all moments, by Bernstein coefficients with subdivision (the paper has a proof by hand);
4. the arithmetic of the proof by hand.
Every part contains a control, a wrong statement that must be rejected."""
import random
import sys
from fractions import Fraction as Fr
from math import comb
random.seed(5)
failed = []
def check(name, ok):
    print(('ok    ' if ok else 'FAIL  ') + name, flush=True)
    if not ok: failed.append(name)

# --- calculus on the hyperbolic plane at one point. A jet is (p, q, dp, dq, sp, sq): phi, psi, their gradients, their trace-free Hessians (s11, s12)
def rnd(): return Fr(random.randint(-9, 9), random.randint(1, 5))
def dot(a, b): return a[0]*b[0] + a[1]*b[1]
def app(s, a): return (s[0]*a[0] + s[1]*a[1], s[1]*a[0] - s[0]*a[1])
def ss(s, t): return 2*(s[0]*t[0] + s[1]*t[1])
def comb2(*terms): return tuple(sum(c*a[i] for c, a in terms) for i in (0, 1))
class Jet:
    def __init__(self, p, q, dp, dq, sp, sq):
        self.v = dict(p=(p, dp), q=(q, dq)); self.dp, self.dq, self.sp, self.sq, self.p, self.q = dp, dq, sp, sq, p, q
        al, be, ga = dot(dp, dp), dot(dq, dq), dot(dp, dq)
        self.v['A'] = (al, comb2((2*p, dp), (2, app(sp, dp)))); self.v['B'] = (be, comb2((2*q, dq), (2, app(sq, dq))))      # alpha, beta
        self.v['C'] = (ga, comb2((p, dq), (1, app(sp, dq)), (q, dp), (1, app(sq, dp))))                                      # gamma
    def mono(self, w):                                       # value and gradient of a monomial, for example 'ppqB'
        val, d = Fr(1), (Fr(0), Fr(0))
        for c in w:
            x, dx = self.v[c]; d = comb2((x, d), (val, dx)); val = val*x
        return val, d
    def f(self, w): return self.mono(w)[0]
    def div(self, w, field):                                 # divergence of monomial * field
        val, d = self.mono(w); p, q, dp, dq, sp, sq = self.p, self.q, self.dp, self.dq, self.sp, self.sq
        X, dX = {'dp': (dp, 2*p), 'dq': (dq, 2*q), 'sq dq': (app(sq, dq), ss(sq, sq)), 'sq dp': (app(sq, dp), ss(sq, sp)), 'sp dp': (app(sp, dp), ss(sp, sp))}[field]
        return dot(d, X) + val*dX
def randjet(): return Jet(rnd(), rnd(), (rnd(), rnd()), (rnd(), rnd()), (rnd(), rnd()), (rnd(), rnd()))

# --- 1. density and identity
def series_ok(J, wrong=0):                                   # (1 + w L1 + w^2 L2 + w^3 L3)^2 = det(lambda^2 - dlambda dlambda - w sym) up to w^3
    p, q, dp, dq = J.p, J.q, J.dp, J.dq; m = p*q; dm = comb2((p, dq), (q, dp)); al, be, ga = J.f('A'), J.f('B'), J.f('C'); g2 = al*be + dot(dm, dm)
    L = [Fr(1), -(ga + 2*m)/2, -g2/8, -(2*m + ga)*g2/16 - m*(al*be - ga*ga)/8*(1 + wrong)]
    mul = lambda a, b: [sum(a[i]*b[k-i] for i in range(k+1)) for k in range(4)]
    lam2 = [Fr(1), -m, Fr(0), Fr(0)]; inv = [Fr(1), m, m*m, m**3]                                                          # lambda^2 = 1 - w m and its inverse
    def entry(i, j):
        d = [Fr(0), -(dp[i]*dq[j] + dp[j]*dq[i])/2, Fr(0), Fr(0)]; t = mul([Fr(0), Fr(0), dm[i]*dm[j]/4, Fr(0)], inv)        # dlambda dlambda = w^2 dm dm/(4 lambda^2)
        return [(lam2[k] if i == j else 0) + d[k] - t[k] for k in range(4)]
    det = [a - b for a, b in zip(mul(entry(0, 0), entry(1, 1)), mul(entry(0, 1), entry(1, 0)))]
    return det == mul(L, L)
def L3(J): m = J.p*J.q; dm = comb2((J.p, J.dq), (J.q, J.dp)); g2 = J.f('AB') + dot(dm, dm); return -(2*m + J.f('C'))*g2/16 - m*(J.f('AB') - J.f('CC'))/8
def fourE(J):  return J.div('A', 'dq') + J.div('pp', 'dq') + J.div('pq', 'dp') - J.f('qA') - J.f('pC')                       # 4 E_psi from L_2 by Euler-Lagrange
def fourE2(J): return 2*J.q*(J.f('A') - J.f('pp')) + 6*J.f('qpp') + 4*J.f('pC') + 2*dot(app(J.sp, J.dp), J.dq)               # the same, multiplied out
def fourE3(J):                                               # (Delta - 2)(psi phi^2 + psi a/2) - |s_phi|^2 psi, a = alpha - phi^2, Delta a = 2 |s_phi|^2
    p, q = J.p, J.q; a = J.f('A') - p*p; da = comb2((2, app(J.sp, J.dp))); lap_pp = 2*J.f('A') + 4*p*p
    lap = 2*q*p*p + 4*p*dot(J.dq, J.dp) + q*lap_pp + (2*q*a + 2*dot(J.dq, da) + 2*q*ss(J.sp, J.sp))/2
    return lap - 2*(q*p*p + q*a/2) - ss(J.sp, J.sp)*q
def divY(J):
    return (-J.div('pqqA', 'dq') - J.div('pBA', 'dq') - J.div('pppqq', 'dq') - J.div('pppB', 'dq') - J.div('ppqqq', 'dp') - J.div('ppqB', 'dp')
            + J.div('ppqB', 'dp') + 2*J.div('ppC', 'sq dq') - J.div('ppB', 'sq dp'))
def identity(J, factor=2): Lam = J.p*(J.q**2 + J.f('B'))/4; return 16*L3(J) - 4*Lam*fourE(J) + factor*J.f('ppC')*ss(J.sq, J.sq) - divY(J) == 0
jets = [randjet() for _ in range(300)]
check('area density: L_1, L_2, L_3 at 300 random jets', all(series_ok(J) for J in jets))
check('control: L_3 with another last coefficient is rejected', not all(series_ok(J, 1) for J in jets[:5]))
check('three forms of 4 E_psi agree', all(fourE(J) == fourE2(J) == fourE3(J) for J in jets))
check('16 (L_3 - Lambda_psi E_psi) = -2 phi^2 gamma |s_psi|^2 + div Y at 300 random jets', all(identity(J) for J in jets))
check('control: the coefficient 1 in the place of 2 is rejected', not all(identity(J, 1) for J in jets[:5]))

# --- 2. the density at phi = psi = 1, grad psi = 2 c_1, s_psi = 3 c_2
def density(J, m=(Fr(4, 5), Fr(1, 10), Fr(-9, 10), Fr(8, 5))):
    S = ss(J.sq, J.sq); T = S*(J.f('pqA') + J.f('pppq') - 2*J.f('ppC'))
    return T + m[0]*J.div('ppqqq', 'dp') + m[1]*J.div('pppqq', 'dq') + m[2]*(J.div('pppB', 'dq') - J.div('pppqq', 'dq')) + m[3]*J.div('pppq', 'sq dq')
D = lambda s: Fr(s)
def G(t, r): return (D('691.2') - 648*t)*r*r + (D('-23.52') + D('218.88')*t - D('194.4')*t*t)*r + D('0.64') - D('7.04')*t + D('63.18')*t*t - D('14.58')*t**3
def Phi(t, r, xi): return G(t, r) + xi*(D('496.8')*r + D('77.76')*t - D('1.92'))
ok = ok2 = True
for _ in range(300):
    c1, x, y, v = rnd(), rnd(), rnd(), (rnd(), rnd()); r = x*x + y*y; t = 2*c1*c1 - 1; xi = 2*c1*c1*x - t - r
    J = Jet(Fr(1), Fr(1), v, (2*c1, Fr(0)), (rnd(), rnd()), (3*x, 3*y)); s1 = app(J.sq, J.dq)
    A = 18*r + D('1.6'); C = D('46.8')*r + D('0.4') - D('3.2')*t - D('1.2')*(xi + t + r); l = comb2((-D('5.4')*t - 36*r, J.dq), (D('4.8'), s1))
    ok &= density(J) == A*dot(v, v) + dot(v, l) + C
    ok2 &= A*C - dot(l, l)/4 == Phi(t, r, xi)
check('density = A |v|^2 + v.l + C at 300 random points', ok); check('Phi = A C - |l|^2/4 at the same points', ok2)

# --- 3. Phi > 0. For fixed c_1^2 = R and |c_2| it is linear in x = Re c_2, so the two ends of the interval for x are enough:
#        (i) x = k, |c_2| = |k|, -1 <= k <= 1, 0 <= R <= (1+k)/2;   (ii) xi = 0, |c_2| = k, 0 <= k <= 1, |R - 1/2| <= k/2
def padd(p, q, f=1):
    r = dict(p)
    for k, v in q.items(): r[k] = r.get(k, 0) + f*v
    return {k: v for k, v in r.items() if v}
def pmul(p, q):
    r = {}
    for (a, b), v in p.items():
        for (c, d), w in q.items(): r[a+c, b+d] = r.get((a+c, b+d), 0) + v*w
    return {k: v for k, v in r.items() if v}
def lin(*t):
    r = {}
    for f, p in t: r = padd(r, p, Fr(f))
    return r
one, X, Y = {(0, 0): Fr(1)}, {(1, 0): Fr(1)}, {(0, 1): Fr(1)}
def PhiPoly(R, Rx, rho, m):                                 # A C - |l|^2/4 as a polynomial on the unit square, for the divergences with weights m; not the formula of part 2
    m1, m3, m4, m5 = m; S = lin((18, rho)); b = lin((4, R), (-1, one)); A = lin((1, S), (2*m1, one)); P = lin((-2, S), (3*(m1 + m3), one), (3*m4, b)); Q = 3*m5
    C = lin((1 + m5, S), (2*m1 + 2*m3, one), (8*m3, R), (2*m4, b), (12*(2*m4 + m5), Rx))
    return padd(pmul(A, C), lin((4, pmul(R, pmul(P, P))), (24*Q, pmul(P, Rx)), (36*Q*Q, pmul(R, rho))), Fr(-1, 4))
def halve(q):
    q = list(q); l, r = [q[0]], [q[-1]]
    while len(q) > 1: q = [(x + y)/2 for x, y in zip(q, q[1:])]; l.append(q[0]); r.append(q[-1])
    return l, r[::-1]
def positive(p):                                            # True only if the Bernstein coefficients are positive on boxes that cover [0,1]^2
    n, m = max(a for a, b in p), max(b for a, b in p); boxes, area, low = 0, Fr(0), None
    st = [([[sum(v*Fr(comb(i, a)*comb(j, b), comb(n, a)*comb(m, b)) for (a, b), v in p.items() if a <= i and b <= j) for j in range(m+1)] for i in range(n+1)], 0)]
    while st:
        B, d = st.pop(); mn = min(min(r) for r in B)
        if min(B[0][0], B[0][-1], B[-1][0], B[-1][-1]) <= 0 or d > 40: return False, boxes, low     # a corner coefficient is a value of p
        if mn > 0: boxes += 1; area += Fr(1, 2**d); low = mn if low is None else min(low, mn); continue
        if d % 2: B = list(map(list, zip(*B)))
        h = [halve(r) for r in B]; two = [[a for a, _ in h], [b for _, b in h]]
        if d % 2: two = [list(map(list, zip(*M))) for M in two]
        st += [(M, d+1) for M in two]
    assert area == 1; return True, boxes, low
half = Fr(1, 2); kk = lin((2, X), (-1, one)); R1 = pmul(Y, lin((half, one), (half, kk))); R2 = lin((half, one), (-half, X), (1, pmul(Y, X))); k2 = pmul(X, X)
fam1 = lambda m: PhiPoly(R1, pmul(R1, kk), pmul(kk, kk), m); fam2 = lambda m: PhiPoly(R2, lin((1, R2), (-half, one), (half, k2)), k2, m)
M = (Fr(4, 5), Fr(1, 10), Fr(-9, 10), Fr(8, 5))
for name, p in (('family (i)', fam1(M)), ('family (ii)', fam2(M))):
    r = positive(p); check('Phi > 0 on %s: %d boxes, lower bound %.4f' % (name, r[1], float(r[2] or 0)), r[0])
check('control: two divergences with weights 0.317, 0.782 are rejected', not positive(fam1((Fr(317, 1000), Fr(0), Fr(0), Fr(782, 1000))))[0])

# --- 4. the proof by hand
def upoly(*t):                                              # product of polynomials in one variable
    r = [Fr(1)]
    for q in t: r = [sum(r[i]*q[k-i] for i in range(len(r)) if 0 <= k-i < len(q)) for k in range(len(r) + len(q) - 1)]
    return r
a, bb, c = [D('691.2'), D(648)], [D('-23.52'), D('-218.88'), D('-194.4')], [D('0.64'), D('7.04'), D('63.18'), D('14.58')]          # t = -tau
lo, hi = [D(1769), D(21123), D(192927), D(204073), D('37791.36')], [D(554), D(10297), D(57054), D(85101), D('37791.36')]
check('(i) bounds for 4ac and b^2, t <= 0', all(4*x >= y for x, y in zip(upoly(a, c), lo)) and all(x <= y for x, y in zip(upoly(bb, bb), hi)) and lo[0] > hi[0] and all(x >= y for x, y in zip(lo, hi)))
bt = lambda t: D('-23.52') + D('218.88')*t - D('194.4')*t*t
check('(i) t >= 0', D('0.64') - D('7.04')**2/(4*D('48.6')) >= D('0.385') and bt(Fr(1, 8)) > 0 and bt(1) > 0 and D('23.52')**2 <= 554 < 939 < 4*D('610.2')*D('0.385') and D('691.2') - 648*Fr(1, 8) == D('610.2'))
check('(iii)', D('1.92') < D('496.8')*D('0.0622')**2 and D('0.0622')**2 < D('0.0039') and D('0.385') - D('23.52')*D('0.0039') > D('0.29') > D('1.92')*D('0.0622'))
pk = lambda k: D('0.64') - D('1.92')*k - D('21.6')*k**2 + D('496.8')*k**3 + D('194.4')*k**4
Ik = lambda k, s: D('5.76') + D('139.68')*k**2 + D('842.4')*k**4 - (1 - s)*(D('77.76')*k - D('194.4')*k**2 + D('14.58')*s)
grid = [Fr(i, 7) for i in range(8)]                          # degree at most 5 in k and 3 in tau, so 8 x 8 points prove the identity
check('(iv) Phi at the other end = (1-tau) p + tau I', all(Phi(-s, k*k, (1 - k)*(k + s)) == (1 - s)*pk(k) + s*Ik(k, s) for k in grid for s in grid))
check('(iv) p > 0', D('1.92') + D('496.8')*D('0.0025') == D('3.162') and D('496.8')*D('0.1') - D('21.6') == D('28.08') and D('3.162')**2 < 4*D('0.64')*D('28.08'))
cub = [D('804.5568'), D('-916.7904'), D('-2309.472'), D('2834.352')]                                      # minimum over k times (139.68 + 194.4 j)
q2 = upoly([D('139.68'), D('194.4')], [D('5.76'), D('-14.58'), D('14.58')]); q2[2] -= D('77.76')**2/4
check('(iv) I > 0', q2 == cub and cub[1] - D('0.49')*cub[3] >= D('-2305.6229') and cub[2] + D('1.4')*cub[3] == D('1658.6208') and D('2305.6229')**2 < 5315898 < 5337818 < 4*cub[0]*D('1658.6208'))
print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
