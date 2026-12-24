"""
Revision analysis 4e: size (false-positive rate) of the AR(1)-null oscillation test of r4c_lrt_ar1.py.
Independent review point: r4c estimates the AR(1) noise parameters from residuals about the FITTED sine, which
deflates them under a true AR(1) null (the sine absorbs part of the slow noise), so the test may be anticonservative.
Simulate series with NO oscillation: log x = AR(1) noise (lag-1 correlation RHO per 7.2 d, SD 0.8, scaled to the real
sampling intervals) at the 123 real dates. Apply
  (a) the r4c recipe: null parameters from residuals about the fitted sine;
  (b) the alternative: null parameters from residuals about the constant mean.
Report the rejection rate at alpha = 0.05 and the bias of the estimated lag-1 correlation.
Usage: python r4e_ar1_size.py pickle RHO n_series n_rep seed out.jsonl
"""

import sys, json, pickle, numpy
from joblib import Parallel, delayed
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S


def lam(t, x):  # identical to r4c_lrt_ar1.lam
    """Likelihood-ratio statistic of the oscillating-mean gamma against the constant-mean gamma for series x at days t."""
    b, _ = S.mle_beta(x)
    nc, _ = S.nll_constant(x, b)
    _, ns, _ = S.fit_sine_gamma(t, x, b)
    return 2 * (nc - ns)


def rep(t, kind, pars, seed):  # identical to r4c_lrt_ar1.rep (AR(1) branch)
    """One AR(1) null replicate and its likelihood-ratio statistic."""
    rng = numpy.random.default_rng(seed)
    rho, sd = pars
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    return lam(t, numpy.exp(e))


fits = pickle.load(open(sys.argv[1], 'rb'))
RHO, n_series, NREP, SEED, OUT = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
t = numpy.asarray(fits['data']['days']['DNA'][0], float)
seed_sequence = numpy.random.SeedSequence([SEED, int(RHO * 100)])


def ar1(rng, rho, sd):
    """AR(1) series with lag-1 correlation rho per 7.2 days and stationary SD sd at the sampling days."""
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    return e


for k, s in enumerate(seed_sequence.spawn(n_series)):
    rng = numpy.random.default_rng(s)
    y = ar1(rng, RHO, 0.8)
    x = numpy.exp(y)
    lo = lam(t, x)
    b, _ = S.mle_beta(x)
    p, _, _ = S.fit_sine_gamma(t, x, b)
    res = y - (numpy.log(p['param_mean']) + p['amp'] * numpy.sin(p['freq'] * t + p['phase']))
    res -= res.mean()
    rho_sine, sd_sine = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0), res.std()
    yc = y - y.mean()
    rho_const, sd_const = max(numpy.corrcoef(yc[:-1], yc[1:])[0, 1], 0.0), yc.std()
    seeds = s.spawn(2 * NREP)
    la = Parallel(n_jobs=-1, batch_size=8)(delayed(rep)(t, 'ar1', (rho_sine, sd_sine), q) for q in seeds[:NREP])
    lc = Parallel(n_jobs=-1, batch_size=8)(delayed(rep)(t, 'ar1', (rho_const, sd_const), q) for q in seeds[NREP:])
    rec = dict(
        rho_true=RHO,
        k=k,
        lam=lo,
        rho_sine=rho_sine,
        sd_sine=sd_sine,
        rho_const=rho_const,
        sd_const=sd_const,
        p_sine_resid=(1 + sum(v >= lo for v in la)) / (NREP + 1),
        p_const_resid=(1 + sum(v >= lo for v in lc)) / (NREP + 1),
    )
    open(OUT, 'a').write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)
