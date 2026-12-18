"""Probability and statistics helpers"""
import functools

import numpy as np


def logsumexp(x, axis=-1):
    """log(sum(exp(x))) along an axis, without overflow"""
    x = np.asarray(x)
    m = x.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0) # All -inf: the sum is 0 and the log -inf, not nan
    with np.errstate(divide="ignore"):
        return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def z_critical(trials, alpha=0.01):
    """z a null hypothesis exceeds with probability alpha/trials (Gaussian tail estimate)"""
    return float(np.sqrt(2*np.log(max(trials, 2)/alpha)))

def igamc(a, x):
    """Q(a, x) = Gamma(a, x)/Gamma(a), the regularized upper incomplete gamma function (the chi-square tail: a chi-square
    statistic X with k degrees of freedom has P-value igamc(k/2, X/2)). By the series for x < a + 1, else the continued
    fraction (Numerical Recipes 6.2), to double precision"""
    from math import exp, lgamma, log
    a, x = float(a), float(x)
    if x <= 0.0:
        return 1.0
    lead = a*log(x) - x - lgamma(a)
    if x < a + 1.0: # P(a, x) by its series, Q = 1 - P
        term = total = 1.0/a
        ap = a
        for _ in range(10000):
            ap += 1.0
            term *= x/ap
            total += term
            if abs(term) < abs(total)*1e-16:
                break
        return max(0.0, 1.0 - total*exp(lead))
    # Q(a, x) by the continued fraction, modified Lentz
    tiny = 1e-300
    b = x + 1.0 - a
    c, d = 1.0/tiny, 1.0/b
    h = d
    for i in range(1, 10000):
        an = -i*(i - a)
        b += 2.0
        d = an*d + b
        d = tiny if abs(d) < tiny else d
        c = b + an/c
        c = tiny if abs(c) < tiny else c
        d = 1.0/d
        delta = d*c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return min(1.0, exp(lead)*h)

def log_binom_half_cdf(n, e):
    """log P(Binomial(n, 1/2) <= e) for every e in an array (or one), exactly, in logs (no overflow at any n): the chance
    a random n-bit window is within e errors of a word. -inf below 0"""
    from math import lgamma, log
    e = np.atleast_1d(np.asarray(e, dtype=np.int64))
    top = int(min(max(e.max(initial=-1), -1), n))
    if top < 0:
        out = np.full(e.shape, -np.inf)
    else:
        k = np.arange(top + 1)
        lt = np.array([lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) for j in k]) - n*log(2) # log P(exactly k)
        cum = np.logaddexp.accumulate(lt)
        out = np.where(e < 0, -np.inf, cum[np.clip(e, 0, top)])
    return out if out.size > 1 else float(out[0])

def deviance_z(k, n, p0=0.5):
    """Signed z-like score of k events in n trials against probability p0 (binomial deviance)"""
    k = np.asarray(k, dtype=np.float64)
    mu = n*p0
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(k > 0, k*np.log(k/mu), 0.0) + np.where(k < n, (n-k)*np.log((n-k)/(n-mu)), 0.0)
    return np.sign(k - mu) * np.sqrt(2*np.maximum(d, 0))

def mixture_variance(d2, iters=8, floor=1e-12):
    """Noise variance per real dimension of observations scattered around equiprobable points, by EM

    d2: (N, P) squared distances of N observations from P points. Each observation is a Gaussian mixture draw
    over the points with one shared variance, which is what the iterations estimate.
    """
    var = np.mean(np.min(d2, axis=1))/2 + floor
    for _ in range(iters):
        logp = -d2/(2*var)
        r = np.exp(logp - logp.max(axis=1, keepdims=True))
        r /= r.sum(axis=1, keepdims=True)
        var = max(np.sum(r*d2)/(2*len(d2)), floor)
    return var

def mixture_fit(y, pts, iters=8, var=None, floor=1e-12):
    """Fit unit-rms observations y to equiprobable points `pts` with Gaussian noise: (mean log-likelihood per observation,
    variance per real axis, mean squared distance to the nearest point)

    The variance is `mixture_variance`'s (EM, `iters` steps), or `var` as given. The C++ kernel (rpps._native.mixture_fit)
    runs it without the (N, P) distance matrix; this loop is the reference."""
    from .. import _accel
    y = np.asarray(y, dtype=np.complex128)
    pts = np.asarray(pts, dtype=np.complex128)
    if _accel.native is not None and len(y):
        return _accel.native.mixture_fit(y, pts, int(iters), 0.0 if var is None else float(var), float(floor))
    d2 = np.abs(y[:, None] - pts[None, :])**2
    near = float(np.mean(np.min(d2, axis=1)))
    if var is None:
        var = mixture_variance(d2, iters, floor)
    logp = -d2/(2*var)
    m = logp.max(axis=1)
    ll = m + np.log(np.sum(np.exp(logp - m[:, None]), axis=1)) - np.log(len(pts)) - np.log(2*np.pi*var)
    return float(np.mean(ll)), float(var), near

@functools.lru_cache(maxsize=1024)
def norm_isf(p):
    """z with P(N(0,1) > z) = p (Acklam's rational approximation, ~1e-9)"""
    p = float(np.clip(p, 1e-300, 1 - 1e-16))
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    q = min(p, 1 - p)
    if q < 0.02425:
        r = np.sqrt(-2*np.log(q))
        z = (((((c[0]*r + c[1])*r + c[2])*r + c[3])*r + c[4])*r + c[5])/((((d[0]*r + d[1])*r + d[2])*r + d[3])*r + 1)
    else:
        r = q - 0.5
        s = r*r
        z = (((((a[0]*s + a[1])*s + a[2])*s + a[3])*s + a[4])*s + a[5])*r/(((((b[0]*s + b[1])*s + b[2])*s + b[3])*s + b[4])*s + 1)
    return -z if p <= 0.5 else z # z above is the lower quantile of q

def gamma_isf(p, n):
    """x with P(X > x) = p for X the mean of n unit exponentials (Gamma(n, 1/n)): Wilson-Hilferty"""
    v = 1/(9*float(n))
    return max(1 - v + norm_isf(p)*np.sqrt(v), 1e-3)**3
