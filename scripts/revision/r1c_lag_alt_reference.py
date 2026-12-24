"""
Revision analysis 1c (Reviewer A-E1, A-O3): rRNA-rDNA phase lag with the original CLR reference (all 21 ASVs) and with a
reference that excludes the dominant ASV_001. With the 21 CLR values, ln x_i - mean_{j != 1} ln x_j = clr_i - mean_{j != 1} clr_j.
Per ASV: shared-period fit (period profiled jointly over rRNA and rDNA; A, psi, K0 separate; gamma likelihood with each
series' beta_corrected), lag = (psi_R - psi_D)/omega in days (positive = rRNA leads); and the peak of the cross-correlation
of the detrended log series within +-4 samples.
Usage: python r1c_lag_alt_reference.py pickle out.json
"""

import os, sys, json, pickle, numpy
from scipy.optimize import minimize, brentq
from scipy.special import polygamma

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S

fits = pickle.load(open(sys.argv[1], 'rb'))
TAUS = numpy.linspace(300, 430, 131)


def fit_fixed_freq(t, x, beta, f):
    """Best amplitude and phase of the oscillating-mean gamma for a fixed frequency f."""
    mb = (x.min(), x.max())
    A = S.GRID_AMP[:, None, None]
    s = A * numpy.sin(f * t[None, :] + S.GRID_PHASE[:, None])[None]
    e = numpy.exp(-s)
    m = numpy.clip(numpy.mean(x * e, -1), *mb)
    nll = beta * numpy.sum(x * e, -1) / m + beta * (len(x) * numpy.log(m) + numpy.sum(s, -1)) + S._const(x, beta)
    ia, ip = numpy.unravel_index(numpy.argmin(nll), nll.shape)
    r = minimize(
        lambda th: S._profile_nll([th[0], f, th[1]], t, x, beta, mb),
        [S.GRID_AMP[ia], S.GRID_PHASE[ip]],
        method='L-BFGS-B',
        bounds=[S.AMP_BOUNDS, (None, None)],
    )
    return r.fun, r.x


def beta_corr(t, x, p):
    """Gamma shape whose trigamma equals the variance of the log residuals about the fitted oscillation."""
    r = numpy.log(x) - numpy.log(p['param_mean']) - p['amp'] * numpy.sin(p['freq'] * t + p['phase'])
    return brentq(lambda b: polygamma(1, b) - numpy.var(r), 1e-6, 1e4)


def ccf_lag(yR, yD, t):
    """Lag (days) at which the cross-correlation of detrended rRNA and rDNA peaks; positive means rRNA leads."""
    yR = yR - numpy.polyval(numpy.polyfit(t, yR, 1), t)
    yD = yD - numpy.polyval(numpy.polyfit(t, yD, 1), t)
    lags = range(-4, 5)
    c = []
    for L in lags:  # corr(R(t), D(t+L)); peak at L > 0 means rRNA leads
        a, b = (yR[: len(yR) - L], yD[L:]) if L >= 0 else (yR[-L:], yD[: len(yD) + L])
        c.append(numpy.corrcoef(a, b)[0, 1])
    return list(lags)[int(numpy.argmax(c))] * 7.1967


out = {}
n = len(fits['otu_labels'])
for ref in ['all21', 'excl_ASV1']:
    Y = {dt: numpy.array(fits['data']['clr_afd'][dt]) for dt in ['DNA', 'RNA']}
    if ref == 'excl_ASV1':
        Y = {dt: Y[dt] - Y[dt][1:].mean(axis=0, keepdims=True) for dt in Y}
    t = numpy.array(fits['data']['days']['DNA'][0], float)
    res = []
    for k in range(n):
        xs = {dt: numpy.exp(Y[dt][k]) for dt in Y}
        betas = {}
        for dt in xs:
            b7, _ = S.mle_beta(xs[dt])
            p, _, _ = S.fit_sine_gamma(t, xs[dt], b7)
            betas[dt] = beta_corr(t, xs[dt], p)
        prof = [sum(fit_fixed_freq(t, xs[dt], betas[dt], 2 * numpy.pi / tau)[0] for dt in xs) for tau in TAUS]
        tau = TAUS[int(numpy.argmin(prof))]
        f = 2 * numpy.pi / tau
        ph = {dt: fit_fixed_freq(t, xs[dt], betas[dt], f)[1] for dt in xs}
        dpsi = numpy.angle(numpy.exp(1j * (ph['RNA'][1] - ph['DNA'][1])))
        res.append(
            dict(
                asv=k + 1,
                tau=float(tau),
                amp_rna=float(ph['RNA'][0]),
                amp_dna=float(ph['DNA'][0]),
                lag_days=float(dpsi / f),
                ccf_lag_days=ccf_lag(Y['RNA'][k], Y['DNA'][k], t),
            )
        )
        print(ref, res[-1], flush=True)
    out[ref] = res
json.dump(out, open(sys.argv[2], 'w'), indent=1)
rng = numpy.random.default_rng(1)
for ref, res in out.items():
    lag = numpy.array([r['lag_days'] for r in res])
    boot = [numpy.mean(rng.choice(lag, len(lag))) for _ in range(10000)]
    print(
        '%s: mean shared-period lag %+.1f d (bootstrap 95%% CI %+.1f to %+.1f), median %+.1f; CCF peak at 0 for %d/21'
        % (
            ref,
            lag.mean(),
            *numpy.percentile(boot, [2.5, 97.5]),
            numpy.median(lag),
            sum(r['ccf_lag_days'] == 0 for r in res),
        )
    )
