"""
Revision analysis 11: are the series with semi-annual single-sine fits annual oscillations with a non-sinusoidal shape?
A single sine fitted to a peaked (non-sinusoidal) annual cycle can lock onto its second harmonic (~182 d). For each of the
42 series we fit the oscillating-mean gamma with the log-mean built from calendar harmonics (fundamental 365.25 d):
   A : log xbar = log K0 + a1 sin(w t) + b1 cos(w t)                       (annual only)
   S : log xbar = log K0 + a2 sin(2 w t) + b2 cos(2 w t)                   (semi-annual only)
   AS: log xbar = log K0 + annual + semi-annual terms                      (both)
K0 is profiled analytically and the shape beta is its joint MLE at the fitted mean, as for the sine fits (sine_mle_fast);
for fixed frequencies the profile objective n log(mean(x e^{-s})) + sum(s) is convex, so the optimum is unique.
Tests (parametric bootstrap under AR(1) fluctuations, as in r4f: noise from the residuals of log x about the null model):
   annual component given semi-annual (S vs AS)    -> do 'semi-annual' series also oscillate annually?
   semi-annual harmonic given annual   (A vs AS)    -> are annual oscillations non-sinusoidal?
Also reports amplitudes of the harmonic components and AIC of AS vs the free-period single sine (both 5 vs 4 parameters).
Usage (from scripts/revision/): python r11_harmonics.py ../../data/param_otu_mle_dict.pickle 1000 ../../data/revision_harmonics.json
"""

import sys, json, pickle, numpy
from scipy.optimize import minimize
from scipy.stats import gamma as G
from joblib import Parallel, delayed
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S

omega_annual = 2 * numpy.pi / 365.25


def design(t, terms):
    """Design matrix of calendar harmonics for days t: 'A' adds the annual sine and cosine, 'S' the semi-annual ones
    (plus an intercept)."""
    cols = []
    if 'A' in terms:
        cols += [numpy.sin(omega_annual * t), numpy.cos(omega_annual * t)]
    if 'S' in terms:
        cols += [numpy.sin(2 * omega_annual * t), numpy.cos(2 * omega_annual * t)]
    return numpy.column_stack(cols)


def fit(t, x, terms):
    """Maximum-likelihood fit of a gamma with log-mean equal to the harmonic terms; returns the coefficients, fitted
    mean, shape and negative log-likelihood."""
    X = design(t, terms)
    n = len(x)

    def f(th):
        """Negative log-likelihood (profiled over the scale) and its gradient for coefficients th."""
        s = X @ th
        e = x * numpy.exp(-s)
        m = e.mean()
        return n * numpy.log(m) + s.sum(), -n * (X.T @ e) / (n * m) + X.sum(0)

    r = minimize(f, numpy.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    s = X @ r.x
    K0 = numpy.mean(x * numpy.exp(-s))
    xbar = K0 * numpy.exp(s)
    beta, _ = S.mle_beta_given_mean(x, xbar)
    nll = -numpy.sum(G.logpdf(x, beta, scale=xbar / beta))
    return dict(theta=r.x, xbar=xbar, beta=beta, nll=nll)


def lam(t, x, h0, h1):
    """Likelihood-ratio statistic comparing harmonic models h0 (nested) and h1."""
    return 2 * (fit(t, x, h0)['nll'] - fit(t, x, h1)['nll'])


def null_rep(t, logmean, rho, sd, h0, h1, seed):
    """One replicate of the AR(1) null: simulate log abundance as logmean plus AR(1) noise and return the likelihood
    ratio of h1 against h0."""
    rng = numpy.random.default_rng(seed)
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    return lam(t, numpy.exp(logmean + e), h0, h1)


def test(t, x, h0, h1, nrep, ss):
    """Parametric-bootstrap likelihood-ratio test of h1 against h0 under an AR(1) null calibrated to the residuals of
    h0; returns (statistic, P)."""
    f0 = fit(t, x, h0)
    obs = 2 * (f0['nll'] - fit(t, x, h1)['nll'])
    res = numpy.log(x) - numpy.log(f0['xbar'])
    res = res - res.mean()
    rho = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
    sd = res.std()
    null = numpy.array([null_rep(t, numpy.log(f0['xbar']), rho, sd, h0, h1, s) for s in ss.spawn(nrep)])
    return float(obs), float((1 + numpy.sum(null >= obs)) / (1 + nrep))


def one(k, dt, P, nrep, seed):
    """All harmonic tests for one series (ASV index k, data type dt)."""
    t = numpy.asarray(P['data']['days'][dt][k], float)
    o = numpy.argsort(t)
    t = t[o]
    x = numpy.exp(numpy.asarray(P['data']['clr_afd'][dt][k], float))[o]
    tau1 = 2 * numpy.pi / P['freq_mle'][dt][k]
    fas = fit(t, x, 'AS')
    a1, b1, a2, b2 = fas['theta']
    # free-period single sine at its joint beta (pickle parameters)
    xb1 = P['param_mean_mle'][dt][k] * numpy.exp(
        P['amp_mle'][dt][k] * numpy.sin(P['freq_mle'][dt][k] * t + P['phase_mle'][dt][k])
    )
    b_1, _ = S.mle_beta_given_mean(x, xb1)
    nll1 = -numpy.sum(G.logpdf(x, b_1, scale=xb1 / b_1))
    ss = numpy.random.SeedSequence([20261104, k, 0 if dt == 'DNA' else 1])
    s_a, s_b = ss.spawn(2)
    lam_ann, p_ann = test(t, x, 'S', 'AS', nrep, s_a)
    lam_semi, p_semi = test(t, x, 'A', 'AS', nrep, s_b)
    return dict(
        asv=k + 1,
        dtype=dt,
        tau_single=float(tau1),
        amp_annual=float(numpy.hypot(a1, b1)),
        amp_semi=float(numpy.hypot(a2, b2)),
        lam_annual_given_semi=lam_ann,
        p_annual_given_semi=p_ann,
        lam_semi_given_annual=lam_semi,
        p_semi_given_annual=p_semi,
        aic_AS_minus_single=float(2 * fas['nll'] + 2 * 5 - (2 * nll1 + 2 * 4)),
    )


if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb'))
    nrep = int(sys.argv[2])
    out = sys.argv[3]
    jobs = [(k, dt) for dt in ['DNA', 'RNA'] for k in range(len(P['otu_labels']))]
    res = Parallel(n_jobs=-1)(delayed(one)(k, dt, P, nrep, 0) for k, dt in jobs)
    json.dump(res, open(out, 'w'), indent=1)
    for grp, lo, hi in [('semi-annual', 150, 230), ('annual', 300, 430), ('other', -1, -1)]:
        g = (
            [r for r in res if (lo <= r['tau_single'] <= hi)]
            if lo > 0
            else [r for r in res if not (150 <= r['tau_single'] <= 230 or 300 <= r['tau_single'] <= 430)]
        )
        if not g:
            continue
        print(
            '%s single-sine periods (n=%d): annual component given semi-annual P<0.05: %d; semi-annual harmonic given annual P<0.05: %d; '
            'median A_annual %.2f, A_semi %.2f; AS better than single sine by AIC: %d'
            % (
                grp,
                len(g),
                sum(r['p_annual_given_semi'] < 0.05 for r in g),
                sum(r['p_semi_given_annual'] < 0.05 for r in g),
                numpy.median([r['amp_annual'] for r in g]),
                numpy.median([r['amp_semi'] for r in g]),
                sum(r['aic_AS_minus_single'] < 0 for r in g),
            )
        )
