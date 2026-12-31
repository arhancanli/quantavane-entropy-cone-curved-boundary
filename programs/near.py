#!/usr/bin/env python3
"""The formulas of Section 10. Parts 1 to 3 use fractions only, parts 4 to 9 floating point (numpy). Under a minute.
1. at random rational points: the two equations for 2 - Delta and the angle formula in the proof on short strips, and the source of a far tail;
2. the powers of d in the proof of the equivalent form, all cases; 3. the constants of the far tail and the quotient of the corner;
4. the corner, where everything is a function of the angle; 5. the integral of f W_0 in two ways; 6. narrow strips: the slope 45/(2 pi);
7. one small copy of a second pair: the change of Q and the value of W; 8. the function T has both signs; 9. the lowest pair of the search.
Not tested: the limits for far groups, and the theorem on densities except the constants of the tail and the corner."""
import sys, random
from fractions import Fraction as Fr
import numpy as np
random.seed(7); failed = []; pi = np.pi
def check(name, ok, text=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('  ' + text if text else ''), flush=True)
    if not ok: failed.append(name)

# ---------- 1. jets of second order in (y, z): [f, f_y, f_z, f_yy, f_yz, f_zz]
class J:
    def __init__(s, *c): s.c = [Fr(x) for x in c] + [Fr(0)]*(6 - len(c))
    def __add__(s, o): o = o if isinstance(o, J) else J(o); return J(*[a + b for a, b in zip(s.c, o.c)])
    __radd__ = __add__
    def __mul__(s, o):
        o = o if isinstance(o, J) else J(o); a, b = s.c, o.c
        return J(a[0]*b[0], a[1]*b[0] + a[0]*b[1], a[2]*b[0] + a[0]*b[2], a[3]*b[0] + 2*a[1]*b[1] + a[0]*b[3], a[4]*b[0] + a[1]*b[2] + a[2]*b[1] + a[0]*b[4], a[5]*b[0] + 2*a[2]*b[2] + a[0]*b[5])
    __rmul__ = __mul__
    def chain(s, v, d1, d2):                     # g(s) with g = v, g' = d1, g'' = d2 at the value of s
        a = s.c; return J(v, d1*a[1], d1*a[2], d1*a[3] + d2*a[1]**2, d1*a[4] + d2*a[1]*a[2], d1*a[5] + d2*a[2]**2)
    def inv(s): x = s.c[0]; return s.chain(1/x, -1/x**2, 2/x**3)
    def log(s, value): x = s.c[0]; return s.chain(value, 1/x, -1/x**2)   # the value of the logarithm is a free number
lap = lambda F, z: z*z*(F.c[3] + F.c[5])
def hess(F, z): f = F.c; return [z*z*f[5] + z*f[2], z*z*f[4] + z*f[1], z*z*f[3] - z*f[2]]     # (e_z,e_z), (e_z,e_y), (e_y,e_y)
def free(H): return [(H[0] - H[2])/2, H[1]]                                                   # trace-free part
dot = lambda a, b: 2*(a[0]*b[0] + a[1]*b[1])
rq = lambda lo, hi: Fr(random.randint(lo, hi), random.randint(5, 17))
def cos4(p, q):                                  # cos 4 (arg p - arg q) for p = (x, y), q
    x, y = p[0]*q[0] + p[1]*q[1], p[1]*q[0] - p[0]*q[1]; x, y = x*x - y*y, 2*x*y; return (x*x - y*y)/(x*x + y*y)
good = [True]*4; bad = [False]*4
for _ in range(60):
    y0, z0, a, b = rq(-20, 20), rq(1, 20), rq(-20, 20), rq(-20, 20); y, z = J(y0, 1), J(z0, 0, 1); L0, L1 = rq(-9, 9), rq(-9, 9)
    U = 1 + y*y + z*z; r2 = (y + -a)*(y + -a) + z*z; rho = 2*z*U.inv(); E = (1 + a*a)*U*r2.inv(); X = rho*rho*(1 + E.log(L0)); e = E.c[0]
    lhs = 2*X.c[0] - lap(X, z0); right = lambda k: rho.c[0]**4*(1 + 6*L0 + k*e); good[0] &= lhs == right(2); bad[0] |= lhs != right(3)
    X = z*z*(r2.log(L1)*Fr(-1, 2)) + Fr(2, 5)*z*z*z*z*r2.inv(); lhs = 2*X.c[0] - lap(X, z0); R4 = z0**6/r2.c[0]**2; good[1] &= lhs == Fr(24, 5)*R4; bad[1] |= lhs != 5*R4
    q2 = (y + -b)*(y + -b) + z*z; pa, pb = z*z*r2.inv()*r2.inv(), z*z*q2.inv()*q2.inv(); sa, sb = free(hess(pa, z0)), free(hess(pb, z0)); c4 = cos4((y0 - a, z0), (y0 - b, z0))
    good[2] &= dot(sa, sb) == 18*pa.c[0]*pb.c[0]*c4; bad[2] |= dot(sa, sb) != 18*pa.c[0]*pb.c[0]
    f4 = free(hess(z*z*z*z, z0)); c0 = cos4((y0 - a, z0), (1, 0)); good[3] &= dot(sa, f4) == 60*pa.c[0]*z0**4*c0; bad[3] |= dot(sa, f4) != 45*pa.c[0]*z0**4*c0
for n, t in enumerate(('(2 - Delta)[rho^2 (1 + l)] = rho^4 (1 + 6 l + 2 e^l)', '(2 - Delta)[z^2 ln(1/r) + (2/5) z^4/r^2] = (24/5) z^6/r^4', '<s_a, s_b> = 18 psi_a psi_b cos 4 omega', '<s_a, Hess z^4> = 60 psi_a z^4 cos 4 theta')):
    check(t + ' (60 points); a wrong constant is rejected', good[n] and bad[n])

# ---------- 2. powers of d: width r = d^2, factor d for a tooth, d^7 for a copy, d^-3 for the other teeth, 1 for psi and z^2
def power(a1, b1, a2, b2, mu=7):
    k, m = a1 + b1, a2 + b2; pre = (a1 + a2) - 3*(3 - a1 - a2) + mu*(b1 + b2); P, S = 6 - 4*k, 6 - 4*m
    return pre + min(2*P + 2*S, P + S, 2*(S + 2) + P - 2, 2*(P + 2) + S - 2)          # distances (r,r), (d,d), (d,r), (r,d)
cases = [(a1, b1, a2, b2) for a1 in range(3) for b1 in range(2) for a2 in range(2) for b2 in range(3) if b1 + b2 <= 2]
low = {c: power(*c) for c in cases}; far = {(a1, b1): a1 - 3*(2 - a1) + 7*b1 + min(8 - 4*(a1 + b1), 2*(8 - 4*(a1 + b1))) for a1 in range(3) for b1 in range(2)}
check('each tooth: only the terms with five factors of its own have the power d^1, all others at least d^2 (%d cases)' % len(cases), all((v == 1) if c[0] + c[1] + c[2] + c[3] == 5 else v >= 2 for c, v in low.items()))
check('a far source: only two teeth factors and one copy give d^1, all others at least d^2', all((v == 1) if c == (2, 1) else v >= 2 for c, v in far.items()), str(far))
check('control: with the width d in the place of d^2 (copies d^3) this is false', min(a1 + a2 - 3*(3 - a1 - a2) + 3*(b1 + b2) + 12 - 4*(a1 + b1 + a2 + b2) for a1, b1, a2, b2 in cases if a1 + b1 + a2 + b2 < 5) < 2)

# ---------- 3. constants, integrals of sin^(2n) over (0, pi) in units of pi
I = lambda n: Fr(1) if n == 0 else I(n - 1)*Fr(2*n - 1, 2*n)
check('far tail: 18 s^6 - 15 s^4 and 60 s^6 cos 4 theta - 15 s^4 have the integral zero', 18*I(3) == 15*I(2) and 60*(I(3) - 8*I(4) + 8*I(5)) == 15*I(2) and 60*(I(3) - 8*I(4) + 7*I(5)) != 15*I(2))
check('far tail: 18 (5/16)(15/4) F^3 G^2 = 3 m^2 int f with m = (15/4) F G, int f = pi F/2; strips: 18 (4/pi^2)(5 pi/16) = 45/(2 pi)', 18*I(3)*Fr(15, 4) == 3*Fr(15, 4)**2/2 and 18*4*I(3) == Fr(45, 2))
lo, hi = Fr(314159265358979, 10**14), Fr(314159265358980, 10**14); quo = lambda x, w: (Fr(1, 30) + Fr(5, 16)*x + Fr(111, 64)*x*x)/(Fr(1, 6) + Fr(5, 4)*w)**2
top, bot = quo(1/lo**2, 1/hi**2), quo(1/hi**2, 1/lo**2)
check('corner: (3/4) a_1 a_3/a_2^2 < 0.96242 and 1/0.96242 > 1.039; the bound 0.9624 is wrong', top < Fr(96242, 10**5) and 1/Fr(96242, 10**5) > Fr(1039, 1000) and bot > Fr(9624, 10**4), '%.8f' % float(top))

# ---------- floating point: w = e^(t + i theta), profiles |y| H(ln|y|) on both half-lines, fields by Fourier multipliers in t,
# R by collocation in theta for v, R S = sin^2(theta) v, for each frequency k; the weight e^(at) with a = 3/2 is used for W only (small r)
class Mesh:
    def __init__(m, dt, M, L=32.):
        n = int(round(L/dt)); m.dt, m.n = dt, n; m.t = (np.arange(n) - n//2)*dt; m.r = np.exp(m.t); x, w = np.polynomial.legendre.leggauss(M)
        m.th = (x + 1)*pi/2; m.w = w*pi/2; m.s, m.c = np.sin(m.th), np.cos(m.th); X = (m.th[:, None] - m.th[None, :])*4/pi + np.eye(M); b = 1/X.prod(1)
        D = (b[None, :]/b[:, None])*4/pi/X; np.fill_diagonal(D, 0); np.fill_diagonal(D, -D.sum(1)); m.k = 2*pi*np.fft.rfftfreq(n, dt)
        m.end = [q/q.sum() for q in (b/m.th, b/(pi - m.th))]
        m.inv = {a: np.linalg.inv((-m.s[:, None]*(D@D) - 4*m.c[:, None]*D)[None] + (4 - (a + 1j*m.k)**2)[:, None, None]*np.diag(m.s)[None]) for a in (0., 1.5)}
        z2 = m.r[:, None]**2*m.s**2; m.z2 = (z2, 2*z2, 2*z2*m.c/m.s, 3*z2*np.cos(2*m.th), 3*z2*np.sin(2*m.th))
    def field(m, H):                                       # H = (H on y > 0, H on y < 0); returns F, F_t, F_theta and the trace-free Hessian
        out = 0; k = m.k[:, None]; z = k == 0; kk = np.where(z, 1, k); den = 1 - np.exp(-2*kk*pi)
        for h, x, sg in ((H[0], pi - m.th, -1), (H[1], m.th, 1)):
            if h is None: continue
            ep, em = np.exp(k*(x - pi)), np.exp(-k*(x + pi)); ch = np.where(z, 1/pi, k*(ep + em)/den); sh = np.where(z, x/pi, (ep - em)/den); cot = np.cos(x)/np.sin(x)
            p = ch - cot*sh; q = (1 + k*k)*sh; hh = np.fft.rfft(h)[:, None]
            out = out + np.array([np.fft.irfft(hh*u, n=m.n, axis=0) for u in (p, 1j*k*p, sg*(q - cot*p), m.s**2*(1 + k*k)*ch, sg*1j*k*m.s**2*q)])
        return out
    def hprod(m, F, G):                                    # trace-free Hessian of F G
        S = m.s**2; return F[0]*G[3] + G[0]*F[3] + S*(F[2]*G[2] - F[1]*G[1]), F[0]*G[4] + G[0]*F[4] + S*(F[1]*G[2] + F[2]*G[1])
    def R(m, S, a=0.):
        g = np.exp(a*m.t)[:, None]; h = np.fft.rfft(S/g/m.s**3, axis=0); return np.fft.irfft(np.einsum('kij,kj->ki', m.inv[a], h), n=m.n, axis=0)*g
    def int(m, F): return float((F/m.s**2@m.w).sum()*m.dt)
    def edge(m, H, u): return sum(float((h*m.r**2*x).sum()*m.dt) for h, x in zip(H, u) if h is not None)   # int f u dy
def pair(m, f, g):                                         # t has the period L; with the weight e^(3t/2) this adds the constant e^(-L/2) W(0) to W (W here is r^2 times the W of the paper); it is taken away again
    F, G = m.field(f), m.field(g); s = F[3:5]; V = dot(s, s); S = m.s**2; W = m.R(dot(s, m.hprod(G, m.z2)), 1.5); W = W - np.outer((m.r/m.r[0])**2, W[0])*np.exp(-m.n*m.dt/2); grad = lambda A, B: S*(A[1]*B[1] + A[2]*B[2])
    Y = m.R(F[0]*dot(G[3:5], G[3:5])) + (F[0]*(grad(G, G) + G[0]**2)/2 - G[0]*grad(F, G))/S       # R<s, Hess psi^2> = R(phi |s_psi|^2) + Z/2
    W0 = [W@e/m.r**2 for e in m.end]; one = [1 + 0*m.t]*2; q = m.int(V*S*(m.z2[0]*Y + 2*G[0]*W)); o = dict(Q=q, W=W0, V=V, F=F, fW=m.edge(f, W0), fW2=m.int(V*G[0]*m.z2[0])/3, f=m.edge(f, one))
    o['neg'] = m.edge(f, [np.minimum(x, 0)**2 for x in W0]); o['Phi1'] = q - 6*o['fW'] + 6*m.edge(f, [1 - np.maximum(1 - x, 0)**2 for x in W0]); return o
bump = lambda t, c, w: (1 - np.minimum(((t - c)/w)**2, 1))**3

# ---------- 4. the corner
m = Mesh(1/8, 48, L=8.); one = np.ones(m.n); F, G = m.field((one, None)), m.field((None, one)); s = F[3:5]
q = 3*m.int(dot(s, s)*G[0]*m.s**2*m.R(dot(s, m.hprod(G, G))))/8; ex = 4/pi*(1/30 + 5/(16*pi**2) + 111/(64*pi**4))
check('corner: 24 a_3 from the solver and from the closed form', abs(q/ex - 1) < 1e-9 and abs(q/(1.01*ex) - 1) > 1e-3, '%.10f %.10f' % (q, ex))
v = ((1 - m.th*m.c/m.s)*np.cos(2*m.th)*m.s**4)@m.w; check('corner: int (1 - th cot th) cos(2 th) sin^4 th dth = -25 pi/96', abs(v + 25*pi/96) < 1e-12)
m = Mesh(1/32, 48); T = 8.; box = lambda t: np.clip((t + .5)/.5, 0, 1)*np.clip((T + .5 - t)/.5, 0, 1); f = (box(m.t), None); o = pair(m, f, (None, box(m.t))); T2 = 4.; b2 = np.clip((m.t + .5)/.5, 0, 1)*np.clip((T2 + .5 - m.t)/.5, 0, 1); o2 = pair(m, (b2, None), (None, b2))
j = np.argmin(abs(m.t + 7)); sl = (o['W'][0][j] - o2['W'][0][j])/(T - T2); check('cut corner: W at the point 0 of the edge falls by 25/(24 pi^2) for each unit of T', abs(sl*24*pi**2/25 + 1) < .01 and o['W'][0][j] < 0, '%.5f against %.5f' % (sl, -25/(24*pi**2)))

# ---------- 5. to 7.
res = []
for dt, M in ((1/32, 48), (1/64, 64)):
    m = Mesh(dt, M); t = m.t; o = pair(m, (bump(t, 0, .8), .5*bump(t, 1.5, .6)), (bump(t, 2., .7), bump(t, -.2, .7))); res.append((o['fW'], o['fW2'], o['Q']))
check('3 int f W_0 dy = int V psi z^2 dA, profiles on both half-lines, two meshes', max(abs(x[0]/x[1] - 1) for x in res) < 1e-4 and abs(res[0][2]/res[1][2] - 1) < 1e-3, '%.7f %.7f' % res[1][:2])
sl = []
for dt, M in ((1/128, 64), (1/256, 64)):
    m = Mesh(dt, M, L=24.); t = m.t; i = m.n//2 - int(round(.5/dt)); r = m.r[i]; f = (bump(t, 0, .8), .4*bump(t, 1., .7)); near = lambda x: np.where(x > .1, x, 1.)
    phi2 = 2/pi*((f[0]*m.r**2/(m.r + r)**4).sum() + (f[1]*m.r**2/near(m.r - r)**4).sum())*dt; V = pair(m, f, (None, f[0]))['V']; E2 = (m.R(V*m.z2[0])@m.end[1])[i]/r**2; q = []
    for tau in (.2, .1, .05): g = bump(t, t[i], tau); q.append(pair(m, f, (None, g/((g*m.r**2).sum()*dt)))['Q'])
    sl.append([(q[1] - q[0])/np.log(2), (q[2] - q[1])/np.log(2), 45/(2*pi)*phi2*E2])
check('narrow strip: slope of Q in ln(1/tau) tends to (45/(2 pi)) phi_2 E_2, not to twice this', all(abs(x[1]/x[2] - 1) < .05 and abs(x[1] - x[2]) < abs(x[0] - x[2]) and abs(x[1]/x[2]/2 - 1) > .3 for x in sl), '; '.join('%.5f %.5f -> %.5f' % tuple(x) for x in sl))
out = []; wr = []
for dt, M in ((1/64, 64), (1/128, 64)):
    m = Mesh(dt, M, L=40.); t = m.t; f1, g1 = bump(t, 0, .6), bump(t, .1, .6); o1 = pair(m, (f1, None), (None, g1)); f, g = (None, bump(t, 0, .4)), (60*bump(t, 0, .4), None)
    X = pair(m, f, g)['W'][0][np.argmin(abs(t + 10))]; s0 = 8.; w = 1e-5; n = int(round(s0/dt)); A = w*np.exp(2*s0)/o1['f']; fN = (A*np.roll(f1, -n), f[1]); base = pair(m, fN, g)
    for nu in (abs(X), 2*abs(X)):
        o = pair(m, fN, (g[0], nu/A*np.roll(g1, -n))); d = (o['Q'] - base['Q'])/w; pr = lambda c: (c*X*nu*o1['fW'] + nu**2*o1['Q'])/o1['f']; i = np.argmin(abs(t + s0)); i1 = np.argmin(abs(t))
        out.append((d, pr(6), o['W'][0][i], X + nu*o1['W'][0][i1])); wr.append(pr(3))
check('small copy of a second pair (scale e^-8, mass 1e-5): change of Q/mass = (6 W_0 nu x_1 + nu^2 Q_1)/w_1', X < 0 and all(abs(x[0]/x[1] - 1) < .02 for x in out) and all(abs(x[0]/v - 1) > .1 for x, v in zip(out, wr)), ' '.join('%.5f/%.5f' % x[:2] for x in out))
check('small copy: W on the tooth is W_0 + nu W_1', all(abs(x[2]/x[3] - 1) < .01 for x in out), ' '.join('%.5f/%.5f' % x[2:] for x in out))

# ---------- 8. T(a,b,c) for the interval profile (f = pi y on y > 0; points -e^(-u), -1, -e^v)
def tri(m, taus):
    S, c = m.s, m.c; ph = 1 + (pi - m.th)*c/S; dph = -c/S - (pi - m.th)/S**2; V = 2*S**4; gp = S**2*dph**2 + ph**2; W = m.r[:, None]*np.exp(1j*m.th); q = []
    for tau in taus:
        x = (m.t - tau)[:, None]; D = np.cosh(x) + c; p = S*S/(4*D*D); dp = S*c/(2*D**2) + S**3/(2*D**3); q.append((p, S*S*m.R(V*p), p*gp - 2*ph*S*S*dph*dp, np.angle(W + np.exp(tau))))
    return sum(m.int(18*ph*q[i][0]*q[j][0]*np.cos(4*(q[i][3] - q[j][3]))*(q[k][1] + q[k][2]/2)) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
v = [(tri(m, (-.25, 0., .25)), tri(m, (-1.25, 0., 1.25))) for m in (Mesh(1/32, 64), Mesh(1/64, 96))]
check('T(a,b,c) for the interval profile: positive for near points, negative for others', all(x[0] > 1 and x[1] < -.005 for x in v) and abs(v[0][1]/v[1][1] - 1) < .01, 'gaps 0.25: %.4f, gaps 1.25: %.5f' % v[1])

# ---------- 9. the lowest pair of the search, nodes +-e^(0.7 k), k = -7..7, linear in y, zero for |y| >= e^5.6 and |y| <= e^-5.6
y9 = np.exp(.7*np.arange(-7, 8)); v = []
f9 = ([0.00034837, 0.00013025, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      [0.00051024, 0.00037645, 0.00057241, 0.00068599, 0.0052749, 0.0076392, 0.015168, 0.0068513, 0.012454, 0.02872, 0.2129, 0.32741, 0.53791, 0.74804, 1])
g9 = ([0, 0, 0, 0.20116, 0.2126, 0.2892, 0.46477, 0.81297, 1, 0.94828, 0.92086, 0.92679, 0.90423, 0.90599, 0.39448],
      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
def prof(m, F): return tuple(np.interp(m.r, np.r_[np.exp(-5.6), y9, np.exp(5.6)], np.r_[0., x, 0.], left=0, right=0)/m.r for x in F)
for dt, M in ((1/32, 48), (1/64, 64), (1/128, 64)): m = Mesh(dt, M); o = pair(m, prof(m, f9), prof(m, g9)); v.append((o['Q']/3/o['neg'], o['fW']/o['fW2'], o['Phi1']))
check('lowest pair of the search: Q/(3 int f (W_0)_-^2) on three meshes', all(47 < x[0] < 47.2 for x in v[1:]) and abs(v[1][0]/v[2][0] - 1) < 2e-3, ' '.join('%.3f' % x[0] for x in v))
# the bounds 5e-4 (coarsest mesh) and 1e-5 (the other two) were chosen after the deviations 1.3e-4 and 1e-6 had been seen; this is a test of the program, not a step of a proof
check('the same pair: int f W_0 in two ways, and the left side of the equivalent form with kappa = 1 is positive', abs(v[0][1] - 1) < 5e-4 and all(abs(x[1] - 1) < 1e-5 for x in v[1:]) and all(x[2] > 0 for x in v), ' '.join('%.6f' % x[1] for x in v))
print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
