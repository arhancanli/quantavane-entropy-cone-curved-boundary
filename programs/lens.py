#!/usr/bin/env python3
"""Numbers for thin lenses in AdS_4 (floating point, numpy). They illustrate Section 4 of the paper and are not part of a proof.

A is a point-like lens at y = 0, D one at infinity, the other edges lie on y > 0 and are written f(y) = y F(ln y).
Then the coefficients of delta^4 of I(A:D|K) are a common constant times the integral of m(k) |F^(k)|^2,
    m(k) = k (1 + k^2) coth(pi k) / ((k^2 + 4)(k^2 + 9)).                                      (the multiplier of the paper)
 1. the multiplier against a direct quadrature over the bulk; 2. interlaced teeth, N periods; 3. a cluster of size r.
Controls: a quadrature on a grid that is too coarse; the wrong sign of the common displacement; weights with 1/l1 + 1/l2 + 1/l3 > 1."""
import sys
import numpy as np
PI = np.pi; failed = []
trapezoid = getattr(np, 'trapezoid', None) or np.trapz
def check(name, ok):
    print(('ok    ' if ok else 'FAIL  ') + name)
    if not ok: failed.append(name)
def m(k):
    k = np.abs(np.asarray(k, float)); small = k < 1e-8; q = np.where(small, 1.0, k)
    return np.where(small, 1 / PI, q / np.tanh(PI * q)) * (1 + k * k) / ((k * k + 4) * (k * k + 9))

# 1. F = exp(-t^2/0.18) - 0.6 exp(-(t-0.7)^2/0.08). Bulk point y + i z = exp(s + i th).
def F(t): return np.exp(-t * t / .18) - .6 * np.exp(-(t - .7) ** 2 / .08)
def Fhat(k): return np.sqrt(2 * PI) * (.3 * np.exp(-.045 * k * k) - .12 * np.exp(-.02 * k * k - .7j * k))
k = np.linspace(-60, 60, 24001); exact = 5 * PI / 32 * np.sum(m(k) * np.abs(Fhat(k)) ** 2) * (k[1] - k[0])
def quadrature(dt, cut):
    """integral of sin(th)^6 |int e^{2(t-s)} F(t) (e^{i th} - e^{t-s})^{-4} dt|^2 over s and cut < th < pi; the sum over t resolves the kernel only for th >> dt"""
    x, w = np.polynomial.legendre.leggauss(120); th = cut + (x + 1) * (PI - cut) / 2; w = w * (PI - cut) / 2
    t = np.arange(-3, 3.5, dt); s = np.arange(-9, 10, .05); r = np.exp(t[None, :] - s[:, None])
    return sum(b * np.sin(a) ** 6 * np.sum(np.abs((r ** 2 / (np.exp(1j * a) - r) ** 4) @ F(t) * dt) ** 2) * .05 for a, b in zip(th, w))
q = quadrature(.005, .025); bad = quadrature(.005, 0.)
print('multiplier %.10f, quadrature over the bulk %.10f, the same on angles that the grid does not resolve %.4f' % (exact, q, bad))
check('the multiplier agrees with the quadrature to 1e-6', abs(q / exact - 1) < 1e-6)
check('control rejected: the unresolved quadrature', abs(bad / exact - 1) > .1)

# 2. teeth. On [0,T] every period of ln y has three boxes of height 3: teeth of B, of C and of the common displacement
def edges(p, sign=-1):  # amplitudes (B, C, common) of the edges of BE, CE, BCE, E
    b, c, s = p[1] + p[2], p[0] + p[2], sign * p[2]; return [(0, c, s), (b, 0, s), (0, 0, s), (b, c, s)]
def forms(rows, N, T, L=60):
    h = T / (3 * N); M = int(np.ceil((T + 22) / h)); M += M % 2; dk = 2 * PI / (M * h); kj = np.fft.fftfreq(M, 1 / M) * dk; K = 2 * PI / h
    S = np.zeros(M)
    for l in range(-L, L + 1):
        kk = kj + l * K; zero = np.abs(kk) < 1e-12; S += np.where(zero, 0, m(kk) * 4 / np.where(zero, 1, kk * kk * h * h))
    S += 2 / (h * h * K) * (1 / (kj + (L + .5) * K) ** 2 + 1 / (-kj + (L + .5) * K) ** 2)
    W = h * h * np.sin(kj * h / 2) ** 2 * S; W[0] = h * h * m(0.); out = []
    for row in rows:
        v = np.zeros(M); v[:3 * N] = np.tile(3 * np.array(row, float), N); out.append(dk / (2 * PI) * np.sum(np.abs(np.fft.fft(v)) ** 2 * W))
    return np.array(out)
target = np.array([1., 1., 1., 9.]); T = 2.; unit = forms([(1 / 3,) * 3], 1, T)[0]; res = {}
print('teeth, p = (1,1,1), length %g in ln y; limit (1, 1, 1; 9). R = xE/(3 x1 + 3 x2 + 3 x3)' % T)
for N in (1, 2, 4, 8, 16, 64, 256, 1024):
    x = res[N] = forms(edges((1, 1, 1)), N, T) / unit
    print('N %5d  x1 %8.4f  x2 %8.4f  x3 %8.4f  xE %8.4f  R %.4f  xE/(sum of roots)^2 %.4f' % (N, *x, x[3] / (3 * x[:3].sum()), x[3] / np.sqrt(x[:3]).sum() ** 2))
rich = lambda a, b: (4 * b - a) / 3
print('extrapolated from N = 256 and 1024: ' + ' '.join('%.4f' % v for v in rich(res[256], res[1024])))
check('the bound xE <= (sum of roots)^2 for every N', all(x[3] < np.sqrt(x[:3]).sum() ** 2 for x in res.values()))
check('the extrapolated values are (1, 1, 1; 9) up to 0.002', np.abs(rich(res[256], res[1024]) - target).max() < 2e-3)
c = [N * (res[N][2] - 1) for N in (64, 256, 1024)]; check('the error of x3 is C/N: N times error %.2f %.2f %.2f' % tuple(c), max(c) / min(c) < 1.02)
check('control rejected: weights (2.7, 2.7, 2.7) at N = 1024', res[1024][3] > 2.7 * res[1024][:3].sum())
check('control rejected: static law xE <= x1 + x2 at N = 1024', res[1024][3] > res[1024][:2].sum())
wrong = [forms(edges((1, 1, 1), +1), N, T) / unit for N in (256, 1024)]
check('control rejected: the other sign of the common displacement', np.abs(rich(*wrong) - target).max() > 1)
short = {N: forms(edges((1, 1, 1)), N, .02) for N in (16, 64)}; short = {N: x[3] / np.sqrt(x[:3]).sum() ** 2 for N, x in short.items()}
print('teeth on an interval of length 0.02 in ln y: xE/(sum of roots)^2 = ' + ', '.join('%.4f at N = %d' % (v, N) for N, v in short.items()))
check('on the short interval the limit is nearer than on the long one', all(v > res[N][3] / np.sqrt(res[N][:3]).sum() ** 2 + .3 for N, v in short.items()))

# 3. cluster: three boxes of size r. For small distances the kernel is (1/pi)(-ln|t| + j0)
a = np.linspace(0, 1, 200001); u = np.linspace(0, 1, 2000001)[1:]
j0 = trapezoid(m(a), a) + trapezoid(np.concatenate([[0], (m(1 / u) - u) / u ** 2]), np.concatenate([[0], u])) - np.euler_gamma
def mean_log(d):  # mean of -ln|x - y| for two unit intervals at distance d
    G = lambda t: 0. if t == 0 else t * t / 2 * np.log(abs(t)) - .75 * t * t
    return -(G(d + 1) - 2 * G(d) + G(d - 1))
def cluster(row, log1r): return ((log1r + j0) * sum(row) ** 2 + sum(row[i] * row[j] * mean_log(abs(i - j)) for i in range(3) for j in range(3))) / PI
def difference(T):  # largest relative difference between the formula, which drops terms of order T^2 ln T, and the program of part 2
    return np.abs(np.array([cluster(r, np.log(3 / T)) for r in edges((1, 1, 1))]) * T ** 2 / forms(edges((1, 1, 1)), 1, T) - 1).max()
d1, d2 = difference(.02), difference(.002); print('cluster formula against part 2: relative difference %.1e at size 0.02, %.1e at size 0.002' % (d1, d2))
check('the difference falls as T^2 ln T does, by a factor between 40 and 100, and is below 1e-4', 40 < d1 / d2 < 100 and d2 < 1e-4)
last = 0; mono = True
for log1r in (20, 100, 1000, 10000):
    x = np.array([cluster(r, log1r) for r in edges((1, 1, 1))]); ratio = x[3] / np.sqrt(x[:3]).sum() ** 2; mono &= ratio > last; last = ratio
    print('cluster ln(1/r) = %5d  xE/(sum of roots)^2 = %.4f' % (log1r, ratio))
check('the cluster tends to the bound, slowly', mono and .999 < last < 1)

print('RESULT ' + ('ALL CHECKS PASSED' if not failed else 'FAILED: ' + '; '.join(failed))); sys.exit(1 if failed else 0)
