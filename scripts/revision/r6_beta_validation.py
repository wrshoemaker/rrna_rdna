"""
Revision analysis 6 (Reviewer A-T1, missing SI figure "compare_clr_to_true_abundance_oscillating"):
does the two-step inference recover sigma (and A, tau) when the mean oscillates?

Pipeline tested = the one used on the data (sine_mle_fast + make_param_mle_otu_dict_fast):
  1. beta_S7 from Eq. S7 (constant-mean MLE), 2. sine fit (mean parameters do not depend on beta),
  3a. beta_joint = joint MLE of the shape at the fitted mean (the default since 2026-10-26),
  3b. beta_corrected from Var of the log-residuals (Eq. S14, the earlier correction).
Simulations, all at the 123 real sampling dates:
  'gamma': independent gamma draws with mean K0 (1 - sigma/2) exp(A sin(omega t + psi)) (the quasi-stationary model itself)
  'slm'  : the SLM (Eq. S1) with K(t) = K0 exp(A sin(omega t + psi)), integrated by Euler-Maruyama in log space,
           for growth timescales tau_g = 1, 7, 30 d (tests the quasi-stationary approximation and autocorrelated samples).
Also checks that the fitted mean parameters do not depend on the beta used in the fit (they cannot: beta factors out of
the score equations for K0, A, tau, psi), by refitting a subset with the true beta.
Usage: python r6_beta_validation.py ../data/param_otu_mle_dict.pickle ../data/revision_beta_validation.json   (~4 min on 2 cores)
Figure: cd .. && python plot_beta_validation_si.py   (writes analysis/beta_validation.png)
"""

import sys, json, pickle, numpy
from scipy.optimize import brentq
from scipy.special import polygamma
from joblib import Parallel, delayed
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S

fits = pickle.load(open(sys.argv[1], 'rb'))
OUT = sys.argv[2]
DAYS = numpy.array(fits['data']['days']['DNA'][0], float)
NREP = 20
SIGMAS = numpy.round(numpy.linspace(0.1, 1.5, 8), 3).tolist()


def beta_corr(t, x, p):
    """Gamma shape whose trigamma equals the variance of the log residuals about the fitted oscillation."""
    r = numpy.log(x) - numpy.log(p['param_mean']) - p['amp'] * numpy.sin(p['freq'] * t + p['phase'])
    v = numpy.var(r)
    return brentq(lambda b: polygamma(1, b) - v, 1e-6, 1e4)


def analyze(x, beta_true, check_true_beta):
    """Fit one simulated series and return the estimates of sigma (constant-mean relation, residual-variance and joint
    MLE), amplitude and timescale."""
    b7, s7 = S.mle_beta(x)
    p, _, _ = S.fit_sine_gamma(DAYS, x, b7)
    bc = beta_corr(DAYS, x, p)
    _, sj = S.mle_beta_given_mean(x, S.fitted_mean(DAYS, p))
    out = dict(
        sigma_S7=s7,
        sigma_corr=2 / (1 + bc),
        sigma_joint=sj,
        A_hat=p['amp'],
        tau_hat=2 * numpy.pi / p['freq'],
        phase_hat=p['phase'],
    )
    if check_true_beta:
        q, _, _ = S.fit_sine_gamma(DAYS, x, beta_true)
        out['max_param_diff_true_beta'] = max(abs(q[k] - p[k]) for k in ['amp', 'freq', 'param_mean'])
    return out


def sim_slm(A, tau, sigma, tau_g, phases, rng, burn=300.0):
    """Simulate the SLM with an oscillating carrying capacity (Euler-Maruyama in log abundance) and sample it at the
    study's days."""
    dt = min(0.02, tau_g / 50)
    omega = 2 * numpy.pi / tau
    n = len(phases)
    y = numpy.log(1 - sigma / 2) + A * numpy.sin(omega * (-burn) + phases)  # start at the mean
    t = -burn
    out = numpy.empty((n, len(DAYS)))
    j = 0
    sq = numpy.sqrt(sigma / tau_g * dt)
    while j < len(DAYS):
        lnK = A * numpy.sin(omega * t + phases)
        y = y + ((1 - numpy.exp(y - lnK)) / tau_g - sigma / (2 * tau_g)) * dt + sq * rng.normal(size=n)
        t += dt
        while j < len(DAYS) and t >= DAYS[j]:
            out[:, j] = y
            j += 1
    return numpy.exp(out)


jobs = []
rng = numpy.random.default_rng(20261026)
for tau in [180.0, 365.0]:
    for A in [0.0, 0.5, 1.0, 2.0, 3.5]:
        for sigma in SIGMAS:
            beta = (2 - sigma) / sigma
            for r in range(NREP):
                ph = rng.uniform(0, 2 * numpy.pi)
                x = rng.gamma(beta, (1 - sigma / 2) * numpy.exp(A * numpy.sin(2 * numpy.pi / tau * DAYS + ph)) / beta)
                jobs.append((dict(kind='gamma', tau=tau, A=A, sigma=sigma, tau_g=None, phase=ph), x, beta, r == 0))
for tau_g in [1.0, 7.0, 30.0]:
    for A in [0.5, 1.0, 2.0]:
        for sigma in [0.2, 0.6, 1.0, 1.4]:
            ph = rng.uniform(0, 2 * numpy.pi, NREP)
            X = sim_slm(A, 365.0, sigma, tau_g, ph, rng)
            for r in range(NREP):
                jobs.append(
                    (
                        dict(kind='slm', tau=365.0, A=A, sigma=sigma, tau_g=tau_g, phase=ph[r]),
                        X[r],
                        (2 - sigma) / sigma,
                        False,
                    )
                )
    sys.stderr.write('simulated tau_g=%g\n' % tau_g)
sys.stderr.write('%d fits\n' % len(jobs))
res = Parallel(n_jobs=-1, batch_size=16)(delayed(analyze)(x, b, c) for _, x, b, c in jobs)
recs = []
for (meta, x, _, _), r in zip(jobs, res):
    lx = numpy.log(x)
    meta.update(r)
    meta['lag1_raw'] = float(numpy.corrcoef(lx[:-1], lx[1:])[0, 1])
    recs.append(meta)
json.dump(recs, open(OUT, 'w'))
