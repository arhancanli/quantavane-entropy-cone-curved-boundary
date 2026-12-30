#!/usr/bin/env python3
"""The formulas of Section 9 (Theorems 15 to 17). Parts 1 to 3 use fractions only, parts 4 to 7 floating point (numpy).
1. identities at random rational points: equation for Z, one source with the constant 5/11, the completed square (with its divergence);
2. the map to the interval [-1,1], second differences of quadratic and cubic forms, the law with m(w) = X - Y w;
3. the comparison of coefficients with Catalan numbers;
4. the corner f = max(y,0), g = max(-y,0), where everything is a function of the angle: Theorem 15 and the completed square with its flux term;
5. the kernels K and J against their definitions; 6. the bound for J and the numbers at M = 16 and M = 100;
7. the quotient of Step 6 for some profiles, and an example near the support of f where the method fails."""
import sys, random
from fractions import Fraction as Q
import numpy as np
random.seed(5); failed = []
def check(name, ok, text=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('  ' + text if text else ''), flush=True)
    if not ok: failed.append(name)

# ---------- 1. Taylor polynomials of degree 4 in (dy, dz) with fractions; frame z d_y, z d_z of the half-plane
N = 4; I = [(i, j) for i in range(N + 1) for j in range(N + 1 - i)]
class T:
    def __init__(s, c): s.c = {k: Q(v) for k, v in c.items() if v}
    def __add__(s, o): o = jet(o); return T({k: s.c.get(k, 0) + o.c.get(k, 0) for k in I})
    __radd__ = __add__
    def __mul__(s, o):
        if not isinstance(o, T): return T({k: v*o for k, v in s.c.items()})
        r = {}
        for (a, b), u in s.c.items():
            for (c, d), v in o.c.items():
                if a + b + c + d <= N: r[a + c, b + d] = r.get((a + c, b + d), 0) + u*v
        return T(r)
    __rmul__ = __mul__
    def __neg__(s): return s*-1
    def __sub__(s, o): return s + (-jet(o))
    def __rsub__(s, o): return jet(o) - s
    def inv(s):
        a = s.c[0, 0]; e = T({k: v/a for k, v in s.c.items() if k != (0, 0)}); r = p = jet(1)
        for _ in range(N): p = p*(-e); r = r + p
        return r*(1/a)
    def dy(s): return T({(a - 1, b): v*a for (a, b), v in s.c.items() if a})
    def dz(s): return T({(a, b - 1): v*b for (a, b), v in s.c.items() if b})
    def at(s): return s.c.get((0, 0), Q(0))
def jet(x): return x if isinstance(x, T) else T({(0, 0): x})
rq = lambda lo=1, hi=30: Q(random.randint(lo, hi), random.randint(7, 19))
def point():
    global y, z, zi
    y = T({(0, 0): rq(-30, 30), (1, 0): 1}); z = T({(0, 0): rq(), (0, 1): 1}); zi = z.inv()
grad = lambda f: (z*f.dy(), z*f.dz())
lap = lambda f: z*z*(f.dy().dy() + f.dz().dz())
hess = lambda f: (z*z*f.dy().dy() - z*f.dz(), z*z*f.dy().dz() + z*f.dy(), z*z*f.dz().dz() + z*f.dz())      # entries 11, 12, 22
shear = lambda f: (lambda h: (h[0] - f, h[1], h[2] - f))(hess(f))
dot = lambda a, b: a[0]*b[0] + a[1]*b[1]
ip = lambda s, t: s[0]*t[0] + 2*s[1]*t[1] + s[2]*t[2]
ap = lambda s, a: (s[0]*a[0] + s[1]*a[1], s[1]*a[0] + s[2]*a[1])
mul = lambda f, a: (f*a[0], f*a[1])
plus = lambda *v: (sum((a[0] for a in v), jet(0)), sum((a[1] for a in v), jet(0)))
div = lambda a: z*z*((zi*a[0]).dy() + (zi*a[1]).dz())
def field(sign=False, n=3):                                  # sum of point sources c z^2/|zeta - a|^4
    r = jet(0)
    for _ in range(n):
        a = rq(-40, 40); q = ((y - a)*(y - a) + z*z).inv(); c = rq()*(random.choice([-1, 1]) if sign else 1); r = r + c*z*z*q*q
    return r
ok = [True]*8
for _ in range(6):
    point(); ph, ps = field(), field(True); s_ph, s_ps = shear(ph), shear(ps); gp, gs = grad(ph), grad(ps)
    Z = ph*(dot(gs, gs) + ps*ps) - 2*ps*dot(gp, gs); src = ip(s_ph, hess(ps*ps))
    rest = lambda c: (2*Z - lap(Z) + c*ph*ip(s_ps, s_ps) - 2*src).at()
    ok[0] &= rest(2) == 0; ok[1] &= rest(3) != 0 and (s_ph[0] + s_ph[2]).at() == 0
    w = (z*ps).dz()*zi; z4 = z*z*z*z; ze = z*z*ip(s_ps, s_ps)                                    # the source at infinity, phi = z^2
    ok[2] &= (w.dy().dy() + w.dz().dz()).at() == 0 and (ps + gs[1] - z*w).at() == 0 and (ip(s_ps, s_ps) - 2*z4*(w.dy()*w.dy() + w.dz()*w.dz())).at() == 0
    def one(k):
        Y = z4*w*w; u = 4*z*w.dz() + 5*w
        return (ze - k*(2*Y - lap(Y)) - z4*(Q(2, 11)*u*u + Q(32, 11)*z*z*w.dy()*w.dy())).at()
    ok[3] &= one(Q(5, 11)) == 0; ok[4] &= one(Q(1, 2)) != 0
    for psi2 in (z*z, field()):                              # completed square: psi_2 = z^2 (|p| = 2) and a general psi_2
        p1 = field(); s1, s2 = shear(p1), shear(psi2); S = ph*ip(s1, s2); pi2 = psi2.inv(); phi = ph.inv()
        W = T({k: rq(-20, 20) for k in I if sum(k) <= 2 and k != (0, 2)}); X = psi2*W
        res = (2*X - lap(X) - S).at(); W = W + T({(0, 2): res/(2*psi2.at()*z.at()**2)}); X = psi2*W
        v, p = mul(phi, gp), mul(pi2, grad(psi2)); g1 = grad(p1); aa = dot(gp, gp) + ph*ph
        Z1 = p1*aa - 2*ph*dot(gp, g1); Z2 = psi2*aa - 2*ph*dot(gp, grad(psi2)); q1 = ip(s1, s1); gW = grad(W); gf2 = grad(ph*ph)
        left = 2*X*ip(s_ph, s_ph)*p1 + S*Z1 + Q(1, 2)*ph*q1*Z2
        d = plus(gW, mul(Q(-1, 2)*ph, ap(s1, plus(mul(jet(2), v), mul(jet(-1), p)))))
        Yv = plus(mul(X, grad(Z1)), mul(-Z1, grad(X)), mul(2*X, ap(s1, gf2)), mul(-2*W*ph*ph, ap(s1, grad(psi2))), mul(-2*ph*psi2*W, gW), mul(W*W*psi2, gp), mul(-W*W*ph, grad(psi2)))
        right = lambda c: 2*ph*psi2*dot(d, d) - Q(1, 2)*ph*ph*ph*psi2*q1*(dot(v, v) + c*dot(p, p) - 1) + div(Yv)
        ok[5] &= (2*X - lap(X) - S).at() == 0 and (left - right(Q(1, 2))).at() == 0; ok[6] &= (left - right(1)).at() != 0
check('equation for Z at 6 random points, profiles g of any sign', ok[0]); check('control: the coefficient 3 in the place of 2 is rejected', ok[1])
check('one source: w is harmonic, psi + e.grad psi = z w, |s|^2 = 2 z^4 |dw|^2', ok[2]); check('one source: sum of squares with the constant 5/11', ok[3])
check('control: the constant 1/2 is rejected', ok[4]); check('completed square with its divergence, 6 points, psi_2 = z^2 and general psi_2', ok[5])
check('control: a wrong coefficient of |p|^2 is rejected', ok[6])
A_, B_ = Q(21, 22), Q(6, 11); check('quadratic form: eigenvalues 9/22 and 3/2, minimum 9/14', (A_ - B_, A_ + B_, A_ - B_**2/A_) == (Q(9, 22), Q(3, 2), Q(9, 14)) and Q(1, 2) + Q(5, 11) == A_ and 2 - Q(10, 11) == 2*B_)

# ---------- 2. position Y, second differences, the law
def Y(y1, y2, y0, r): return (r*r - (y1 - y0)*(y2 - y0))/(r*(y1 - y2))
ok1 = all(Y(y0 + r, y2, y0, r) == 1 and Y(y0 - r, y2, y0, r) == -1 for y0, r, y2 in [(rq(-9, 9), rq(), 50 + rq()) for _ in range(20)])
vals = [Q(s*k) for s in (1, -1) for k in (32, 33, 40, 77, 1000, 10**6)]
check('Y is 1 and -1 at the ends of I; |Y| >= 16 at 32 half lengths and more', ok1 and all(abs(Y(a, b, 0, 1)) >= 16 for a in vals for b in vals if a != b))
check('control: 16 half lengths are not enough on opposite sides', abs(Y(Q(16), Q(-16), 0, 1)) < 16)
c = {}; tri = lambda a, b, d: sum(c.setdefault(tuple(sorted(k)), rq(-20, 20))*a[k[0]]*b[k[1]]*d[k[2]] for k in [(i, j, l) for i in (0, 1) for j in (0, 1) for l in (0, 1)])
VA, VD = rq(), rq(); add = lambda *v: [sum(t) for t in zip(*v)]; gA, gD = [1, 0], [0, 1]; v0 = [VA, VD]
cub = lambda g: tri(g, g, g); DD = lambda q: q(add(v0, gA, gD)) - q(add(v0, gA)) - q(add(v0, gD)) + q(v0)
check('second difference of the cubic form', DD(cub) == (3 + 6*VA)*tri(gA, gA, gD) + (3 + 6*VD)*tri(gA, gD, gD) and DD(lambda g: g[0]*rq(3, 3)*0 + g[1]*5) == 0)
check('control: 3 + 3 V in the place of 3 + 6 V is rejected', DD(cub) != (3 + 3*VA)*tri(gA, gA, gD) + (3 + 3*VD)*tri(gA, gD, gD))
def gap(U, bB, bC, Yc, d2=.01):                              # sum of the roots minus root of x_E, over delta^2, for m(w) = 1 - Yc w
    r = lambda u: abs(u)*np.sqrt(1 - Yc*d2*u)
    return r(U - bB) + r(U - bC) + r(U - bB - bC) - r(U)
cases = [(random.uniform(-3, 5), random.uniform(.2, 3), random.uniform(.2, 3)) for _ in range(4000)]
check('the law for m(w) = X - Y w with Y > 0', min(gap(*k, 1.) for k in cases) > 0, 'smallest gap %.1e' % min(gap(*k, 1.) for k in cases))
check('control: with Y < 0 it fails for U_B, U_C > 0 > U_BC', gap(3., 2., 2., -1.) < 0)

# ---------- 3. coefficients
al, be, ca, cb, good = Q(1), Q(1), Q(1), Q(1), True
for n in range(400):
    al *= (n + 3)*(n + Q(1, 2))/((n + 1)*(n + 6)); be *= (n + 3)*(2*n + 5)*(n + Q(1, 2))/((n + 1)*(2*n + 3)*(n + 6)); ca *= (n + Q(1, 2))/(n + 2); cb *= (n + Q(3, 2))/(n + 3)
    good &= al <= ca and be <= cb and 2*(2*n + 3)**2*(n + 1)*(n + 6) - 2*(n + 3)**2*(2*n + 5)*(2*n + 1) == 2*(4*n**3 + 4*n**2 - 3*n + 9) > 0
    if n == 0: first = (al, be, ca, cb)
check('400 coefficients are below those of 1 + x and (1 + x)^2', good and first == (Q(1, 4), Q(5, 12), Q(1, 4), Q(1, 2)))

# ---------- 4. the corner: phi, psi, X depend on the angle only; -X'' + 2X/sin^2 = source/sin^2
pi = np.pi; gx, gw = np.polynomial.legendre.leggauss(100)
def gl(a, b): return (b - a)/2*gx + (a + b)/2, (b - a)/2*gw
def h(t):                                                    # 1 - t cot t and its derivative
    sm = t < .05; u = np.where(sm, .5, t)
    return np.where(sm, t**2/3 + t**4/45 + 2*t**6/945, 1 - u/np.tan(u)), np.where(sm, 2*t/3 + 4*t**3/45 + 4*t**5/315, -1/np.tan(u) + u/np.sin(u)**2)
Psi = lambda t: h(t)[0]/pi; dPsi = lambda t: h(t)[1]/pi; Phi = lambda t: h(pi - t)[0]/pi; dPhi = lambda t: -h(pi - t)[1]/pi; sin = np.sin
def R(S, t):                                                 # bounded solution and its derivative
    g = [pi - (pi - t)*2**k for k in range(60) if (pi - t)*2**k < pi][::-1]; g = [0.] + g          # panels that shrink towards t
    a, wa = [np.concatenate(q) for q in zip(*[gl(*q) for q in zip(g, g[1:])])]; b, wb = gl(t, pi); i1 = (h(a)[0]*S(a)/sin(a)**2*wa).sum(); i2 = (h(pi - b)[0]*S(b)/sin(b)**2*wb).sum()
    return (h(pi - t)[0]*i1 + h(t)[0]*i2)/pi, (-h(pi - t)[1]*i1 + h(t)[1]*i2)/pi
S1 = lambda t: 2*sin(t)**4/pi**2*Phi(t)                      # phi |s_psi|^2
def S2(t):                                                   # <s_phi, Hess psi^2> = (sin^2/pi)(T_tt - T_xx), T = Hess psi^2
    a, d = Psi(t), dPsi(t); dd = 2*a/sin(t)**2; f1, f2 = 2*a*d, 2*d*d + 2*a*dd
    return sin(t)**2/pi*(sin(t)**2*f2 + 2*sin(t)*np.cos(t)*f1)
t, wt = gl(0, pi); E, dE = np.array([R(S1, q) for q in t]).T; Ch = np.array([R(S2, q)[0] for q in t])
sn = sin(t); a, b = Psi(t), Phi(t); pa, pb = sn*dPsi(t), sn*dPhi(t); Zc = b*(pa**2 + a**2) - 2*a*pa*pb
check('corner: R<s_phi, Hess psi^2> = R(phi|s_psi|^2) + Z/2', np.abs(Ch - E - Zc/2).max() < 1e-9, 'largest difference %.1e' % np.abs(Ch - E - Zc/2).max())
ratio = Ch/(b*(a**2 + pa**2)); check('corner: Theorem 15, lower bound 9/22 = 0.4091', ratio.min() > 9/22, 'smallest quotient %.4f' % ratio.min())
a3x = (1/30 + 5/(16*pi**2) + 111/(64*pi**4))/(6*pi); val = (2*sn**2/pi**2*a*Ch*wt).sum()/8
check('corner: the new formula for a_3 gives the value of Section 7', abs(val/a3x - 1) < 1e-9, 'a_3 = %.10f' % val)
low = 9/112*(2*sn**2/pi**2*b*a**3*wt).sum(); check('corner: lower bound for a_3', 0 < low < a3x, '%.6f < %.6f' % (low, a3x))
v, p = pb/b, pa/a; dW = sn*(dE/a - E*dPsi(t)/a**2); dA = wt/sn**2; W0 = (h(pi - t)[0]*S1(t)/sn**2*wt).sum(); q1 = 2*sn**4/pi**2
t1 = (q1*a*E*dA).sum(); t2 = 2*(b*a*(dW - b*sn**2/pi*(2*v - p)/2)**2*dA).sum(); nn = .5*(b**3*a*q1*(v**2 + p**2/2 - 1)*dA).sum(); fl = W0**2/pi
check('corner: the four terms of the identity with the square give 24 a_3', abs((t1 + t2 - nn + fl)/(24*a3x) - 1) < 1e-8, 'terms %.5f + %.5f - %.5f + %.5f, 24 a_3 = %.5f' % (t1, t2, nn, fl, 24*a3x))
check('control: the flux 2f in the place of 3f is rejected', abs((t1 + t2 - nn + fl*2/3)/(24*a3x) - 1) > 1e-2)

# ---------- 5. kernels
ell = lambda t: -np.log(2*np.sinh(t/2)); k0 = 63*pi/256; ch, sh = np.cosh, np.sinh
K = lambda t: (1.6*ch(3*t) - .6*ch(2*t))*ell(t) + t/2*(1.6*sh(3*t) - .6*sh(2*t)) - 1.6*ch(2*t) - .2*ch(t) - 7/60
def Kser(t): n = np.arange(4, 4000.); return (n*(n*n - 1)/((n*n - 4)*(n*n - 9))*np.exp(-n*t)).sum() - .3*(143/60 - t)*np.exp(-2*t) - .8*(17/60 + t)*np.exp(-3*t)
def direct(t, fun):                                          # integral over xi and theta, panels around the two sources e^(+-t/2) and the origin
    xs = sorted({e for e in (0, .25*t, .45*t, .5*t, .55*t, .75*t, t, 2*t, 5*t, 20*t, 1., 3., 9.) if e <= 9}); ts = [e for e in (0, .02*t, .1*t, .5*t, t, 3*t, 10*t, 40*t) if e < 1] + [1., pi]; tot = 0
    for a, b in zip(xs, xs[1:]):
        s, ws = gl(a, b)
        for c, d in zip(ts, ts[1:]): th, wh = gl(c, d); tot += 2*(fun(s[:, None], th[None, :])*ws[:, None]*wh[None, :]).sum()
    return tot
hh = lambda q, th: 2*sh(q/2)**2 + 2*sin(th/2)**2
def fJ(t): return lambda s, th: (sin(th)**2/(4*hh(s - t/2, th)*hh(s + t/2, th)))**3*ch(2*s)*sin(th)**4
def fK(t):
    def f(s, th):
        ze = np.exp(s + 1j*th); b, d = np.exp(t/2), np.exp(-t/2); c = ((ze - b)*(ze.conj() - d)/((ze.conj() - b)*(ze - d))).real
        return 16/(5*pi)*sin(th)**2*(sin(th)**2/(4*hh(s - t/2, th)*hh(s + t/2, th)))**2*(2*c*c - 1)
    return f
def Jsym(t):                                                 # the formula in the symmetric coordinates
    m = np.tanh(t/4); l = np.log(m); tot = 0
    for a, b in zip([l - 12, l - 3, l - .5, l + .5, l/2, -.5, .5, 3], [l - 3, l - .5, l + .5, l/2, -.5, .5, 3, 12]):
        r, wr = gl(a, b); u, wu = gl(0, pi/2); th = 2*pi*sin(u/2)**2; ww = pi*sin(u)*wu; x = np.exp(2*r)[:, None]; e = m*m/x; c2 = np.cos(2*th)[None, :]
        Ee, Ex = 1/(1 - 2*e*c2 + e*e), 1/(1 - 2*x*c2 + x*x); tot += (sin(th)[None, :]**10*Ee**3*Ex**4*((1 + x)**2 + 4*x*np.cos(th)[None, :]**2)*wr[:, None]*ww[None, :]).sum()
    return (1 - m*m)**6*tot
ts = (.1252, .05, .01); dK = [abs(direct(q, fK(q)) - K(q)) for q in ts]; dS = [abs(Kser(q) - K(q)) for q in (.05, .3, 1.)]
check('K: closed form, residues and the integral over the bulk agree', max(dK) < 1e-6 and max(dS) < 1e-10, 'differences %.1e, %.1e' % (max(dK), max(dS)))
check('control: 7/60 replaced by 8/60 is rejected', abs(direct(.05, fK(.05)) - K(.05) + 1/60) > 1e-3)
tt = np.linspace(1e-4, .5, 5000); check('K >= l - 23/12 for 0 < t <= 1/2', (K(tt) - ell(tt) + 23/12).min() >= -1e-12)
dJ = [abs(direct(q, fJ(q))/Jsym(q) - 1) for q in ts]; check('J: definition and symmetric coordinates agree', max(dJ) < 1e-6, 'relative difference %.1e' % max(dJ))
th, wh = gl(0, pi)
def av(x): Ex = 1/(1 - 2*x*np.cos(2*th) + x*x); q = sin(th)**10*Ex**3*wh/k0; return q.sum()*(1 + x)**5, (q*Ex*((1 + x)**2 + 4*x*np.cos(th)**2)).sum()*(1 + x)**4
check('the two averages over the angle', max(max(av(x)) for x in (.05, .1, .3, .5, .7, .9, 1.)) <= 1)

# ---------- 6. bound for J and numbers
def cJ(m): return np.log(4) - np.log(1 - m*m) - 1.977 + 4.5*m + .5*((1 + 6*m + m*m)/(1 - m)**8 - 1) + .5*((1 - m)**-6 - 1) + (1 + 6*m**2 + m**4)/(1 - m*m)**8/224 + 1/128
check('bound for J', all(Jsym(q)/k0 - ell(q) <= cJ(np.tanh(q/4)) for q in (.1252, .08, .05, .02, .01, .003)), 'at t = 0.1252: %.4f <= %.4f' % (Jsym(.1252)/k0 - ell(.1252), cJ(np.tanh(.0313))))
def rho(M, c): L = np.log(2*np.sqrt(M*M - 1)); return 40/21*((M - 1)/(M + 1))**2*(L - 23/12)**2/(L - c)
mu = lambda M: M - np.sqrt(M*M - 1)
check('numbers for M = 16', cJ(.0313) < -.06 and mu(16) <= .0313 and abs(np.log(2*np.sqrt(255)) - 3.4637) < 1e-4 and rho(16, .06) > 1.04, 'bound %.4f, quotient %.4f' % (cJ(.0313), rho(16, .06)))
check('numbers for M = 100', cJ(.00501) < -.5 and mu(100) <= .00501 and abs(np.log(2*np.sqrt(9999)) - 5.2982) < 1e-4 and rho(100, .5) > 4.3 and 4/3*(1 - 1/4.3) > 1, 'bound %.4f, quotient %.4f, factor %.4f' % (cJ(.00501), rho(100, .5), 4/3*(1 - 1/4.3)))
check('control: M = 15 is out of reach of these bounds', rho(15, -cJ(mu(15))) < 1)

# ---------- 7. quotient of Step 6 with the exact kernels; nodes of Chebyshev type, own cell of the logarithm in closed form
tg = np.geomspace(1e-3, .45, 60); Jg = np.array([Jsym(q)/k0 - ell(q) for q in tg])
def quot(M, H, n=300):
    a = np.arctanh(1/M); p = (np.arange(n) + .5)/n*pi; tau = -a*np.cos(p); W = H(tau/a)*sin(p)*pi/n; D = np.abs(tau[:, None] - tau[None, :]); np.fill_diagonal(D, a*sin(p)/(2*n)); m = W.sum()
    Kq, Jq = W@K(D)@W, W@((ell(D) + np.interp(D, tg, Jg))*np.exp(-tau[:, None] - tau[None, :]))@W*k0
    return 675/(4*pi**2)*Kq**2/(W*np.exp(2*tau)).sum()/(360/pi**3*m*Jq), W@ell(D)@W/m**2 - np.log(2*np.sqrt(M*M - 1))      # with the exponential factors, not their bound e^(4a)
prof = {'least energy': lambda x: (1 - x*x)**-.5, 'constant': lambda x: 1 + 0*x, '1 - x^2': lambda x: 1 - x*x, 'two ends': lambda x: 1.*(abs(x) > .95), 'six teeth': lambda x: 1.*(np.cos(6*pi*x) > .6)}
r16 = {k: quot(16, H) for k, H in prof.items()}; check('3 Lambda^2/int f over the bound for N by J, at M = 16, above 1.04, mean of l above its bound', all(q > 1.04 and e > -1e-3 for q, e in r16.values()), ', '.join('%s %.2f' % (k, q[0]) for k, q in r16.items()))
q10 = quot(10, prof['least energy'])[0]; check('the same at M = 10 for the least energy', abs(q10 - 1.10) < .005, '%.3f' % q10)
# near the support of f the term N wins: f = (y - 1)(b - y) on [1, b], g_1 at 0, g_2 at infinity, W_0 = 15/(2 pi) y^-2 (K*H)(ln y)
def terms(be, n=300):
    a = np.log(be)/2; sc = np.sqrt(be); al, bt = 1/sc, sc; f = lambda q: (q - al)*(bt - q); fp = lambda q: al + bt - 2*q   # scaled to [e^-a, e^a]
    p = (np.arange(n) + .5)/n*pi; tau = -a*np.cos(p); W = a*sin(p)*pi/n; H = f(np.exp(tau))*np.exp(-tau)
    D = np.abs(tau[:, None] - tau[None, :]); np.fill_diagonal(D, a*sin(p)/(2*n)); c0 = 15/(2*pi)*K(D)@(H*W); flux = 3*(H*c0**2*np.exp(-2*tau)*W).sum()
    def ph(y, z):
        A = lambda u: .5*(u/(1 + u*u) + np.arctan(u)); B = lambda u: -.5/(1 + u*u); C = lambda u: .5*(np.arctan(u) - u/(1 + u*u)); u1, u2 = (al - y)/z, (bt - y)/z
        return 2/(pi*z)*(f(y)*(A(u2) - A(u1)) + fp(y)*z*(B(u2) - B(u1)) - z*z*(C(u2) - C(u1)))
    N_ = L_ = 0; e = 1e-5; xs = [-9, -4, -2*a, -a, -.9*a, 0, .9*a, a, 2*a, a + 3, a + 9]; ts = [0, .02, .1, .4, 1., 2., pi]
    for x0, x1 in zip(sorted(xs), sorted(xs)[1:]):
        s, ws = gl(x0, x1)
        for c, d in zip(ts, ts[1:]):
            th, wh = gl(c, d); y, z = np.exp(s)[:, None]*np.cos(th)[None, :], np.exp(s)[:, None]*sin(th)[None, :]; q = ph(y, z)
            gy, gz = (ph(y + e*z, z) - ph(y - e*z, z))/(2*e), (ph(y, z*(1 + e)) - ph(y, z*(1 - e)))/(2*e)
            L_ += (18*q**2*sin(th)[None, :]**2*np.cos(4*th)[None, :]*ws[:, None]*wh[None, :]).sum()
            N_ += (9*q**3*np.exp(-2*s)[:, None]*sin(th)[None, :]**4*(1 + (gy**2 + gz**2)/q**2)*ws[:, None]*wh[None, :]).sum()
    return N_, flux, abs(L_/(3*(H*c0*W).sum()) - 1)
n1, f1, e1 = terms(9.); n2, f2, e2 = terms(17/15)
check('3 int f W_0 dy = int phi^2 <s_1,s_2> dA', max(e1, e2) < 1e-4, 'relative differences %.1e, %.1e' % (e1, e2))
check('N against the flux term: larger for f on [1,9], smaller for f on [15,17] (g_1 at 0, g_2 at infinity)', n1 > f1 and n2 < f2, 'quotients %.3f and %.3f' % (n1/f1, n2/f2))
print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
