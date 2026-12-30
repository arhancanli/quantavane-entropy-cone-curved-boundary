#!/usr/bin/env python3
"""The corner value of the third coefficient (Section 7, remark (b)), floating point (numpy).
1. from the corner function A(w) of exact surfaces: boost angle by quadrature against the series, then A' as a power series in w;
2. from Theorem 9: a_2, T_1 and T_2 as integrals over the angle 0 < th < pi (areas per unit of ln r)."""
import sys
import numpy as np
from math import factorial
pi = np.pi; failed = []
def check(name, ok, text=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('  ' + text if text else ''), flush=True)
    if not ok: failed.append(name)
x, w = np.polynomial.legendre.leggauss(120)
def quad(f, a, b): return (f((b - a)/2*x + (a + b)/2)*w).sum()*(b - a)/2
a2x = (1/6 + 5/(4*pi**2))/(4*pi); a3x = (1/30 + 5/(16*pi**2) + 111/(64*pi**4))/(6*pi)
print('closed forms: a_2 = %.10f, a_3 = %.10f, a_1 a_3/a_2^2 = %.4f' % (a2x, a3x, a3x/(2*pi*a2x**2)))

# 1. boost angle: arcosh(1/(2g)) + k int_0^oo ds/(X + sqrt X), X = 1/2 + g cosh s, k^2 = 1/4 - g^2
def poch(c, j): r = 1.0; [r := r*(c + i) for i in range(j)]; return r
coef = [poch(.5, j)*poch(j + 1.5, j)/factorial(j)**2 for j in range(60)]
def angle(k):
    g = np.sqrt(.25 - k*k); f = lambda s: 1/(.5 + g*np.cosh(s) + np.sqrt(.5 + g*np.cosh(s)))
    return np.arctanh(2*k) + k*sum(quad(f, i, i + 1) for i in range(45))
err = max(abs(angle(k)/(pi*sum(c*k**(2*j + 1) for j, c in enumerate(coef))) - 1) for k in (.02, .1, .2, .3))
check('series of the boost angle against quadrature at k = 0.02, 0.1, 0.2, 0.3', err < 1e-11, 'relative difference %.1e' % err)
wrong = coef[:]; wrong[2] = 3.0; err = abs(angle(.2)/(pi*sum(c*.2**(2*j + 1) for j, c in enumerate(wrong))) - 1)
check('control: the third coefficient 3 in the place of 189/64 is rejected', err > 1e-6)
n = 5                                                       # power series in q = k^2 up to q^4
mul = lambda a, b: np.array([sum(a[i]*b[j - i] for i in range(j + 1)) for j in range(n)])
t = pi*np.array(coef[:n]); T2 = np.zeros(n); T2[1:] = mul(t, t)[:n - 1]                       # angle/k and angle^2
def compose(c):                                             # sum c_j (angle^2)^j
    r, p = np.zeros(n), np.eye(n)[0]
    for cj in c: r = r + cj*p; p = mul(p, T2)
    return r
W = compose([0] + [2/factorial(2*j) for j in range(1, n)]); den = mul(t, compose([1/factorial(2*j + 1) for j in range(n)]))      # w = 2 cosh - 2, sinh(angle)/k
dA = np.zeros(n); rem = np.eye(n)[0]*.5
for j in range(n): dA[j] = (rem[j] - sum(den[j - i]*dA[i] for i in range(j)))/den[0]                  # A' = k/(2 sinh) in powers of q
out, p, rem = [], np.eye(n)[0], dA.copy()
for j in range(3): out.append(rem[j]/p[j]); rem = rem - out[-1]*p; p = mul(p, W)
a1, a2, a3 = out[0], -out[1]/2, out[2]/3
check('from the corner function: a_1 = 1/(2 pi), a_2, a_3', max(abs(a1*2*pi - 1), abs(a2/a2x - 1), abs(a3/a3x - 1)) < 1e-10, 'a_1 = %.10f, a_2 = %.10f, a_3 = %.10f' % (a1, a2, a3))

# 2. Theorem 9. phi = (1 - (pi-th) cot(pi-th))/pi, psi = (1 - th cot th)/pi, |s|^2 = 2 sin^4/pi^2 for both, area element dth/sin^2
def h(t):                                                   # 1 - t cot t and its derivative
    small = t < .05; u = np.where(small, .5, t)
    return np.where(small, t**2/3 + t**4/45 + 2*t**6/945, 1 - u/np.tan(u)), np.where(small, 2*t/3 + 4*t**3/45 + 4*t**5/315, -1/np.tan(u) + u/np.sin(u)**2)
psi = lambda t: h(t)[0]/pi; dpsi = lambda t: h(t)[1]/pi; phi = lambda t: h(pi - t)[0]/pi; dphi = lambda t: -h(pi - t)[1]/pi
S = lambda t: 2*np.sin(t)**4/pi**2
A2 = quad(lambda t: phi(t)**2*S(t)/np.sin(t)**2, 0, pi)/8
def T2f(sign): return quad(lambda t: S(t)/np.sin(t)**2*(phi(t)*psi(t)*(np.sin(t)**2*dphi(t)**2 + phi(t)**2) + sign*2*phi(t)**2*np.sin(t)**2*dphi(t)*dpsi(t)), 0, pi)/16
# R: -y'' + 2 y/sin^2 = source/sin^2 with the solutions h(t), h(pi-t) and the Wronskian pi
def inner(t): return (h(pi - t)[0]*quad(lambda s: h(s)[0]*S(s)*psi(s)/np.sin(s)**2, 0, t) + h(t)[0]*quad(lambda s: h(pi - s)[0]*S(s)*psi(s)/np.sin(s)**2, t, pi))/pi
nodes = pi/2*(x + 1); T1 = sum(S(t)*phi(t)/np.sin(t)**2*inner(t)*wt for t, wt in zip(nodes, w))*pi/2/8; T2v = T2f(-1)
check('Theorem 9 for the corner: a_2', abs(A2/a2x - 1) < 1e-9, '%.10f' % A2)
check('Theorem 9 for the corner: T_1 + T_2 = a_3', abs((T1 + T2v)/a3x - 1) < 1e-8, 'T_1 = %.10f, T_2 = %.10f, sum = %.10f' % (T1, T2v, T1 + T2v))
check('closed forms of T_1 and T_2', abs(8*pi**6*T1/(7*pi**5/360 - 7*pi**3/48 + pi/64) - 1) < 1e-7 and abs(8*pi**6*T2v/(pi**5/40 + 9*pi**3/16 + 147*pi/64) - 1) < 1e-9)
check('control: T_2 with the other sign of the gradient term is rejected', abs((T1 + T2f(1))/a3x - 1) > 1e-2)
check('control: T_2 alone is rejected', abs(T2v/a3x - 1) > 1e-2)
print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
