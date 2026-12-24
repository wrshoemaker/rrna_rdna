"""
Revision analysis 4f: r4c with a calibrated AR(1) null. Identical to r4c_lrt_ar1.py except that the AR(1) noise
parameters (lag-1 correlation, SD) are estimated from residuals about the CONSTANT mean, not about the fitted sine.
r4e_ar1_size.py showed that the r4c recipe is anticonservative (rejection rate 0.15 at nominal 0.05 for a true AR(1)
with rho = 0.6, because the fitted sine absorbs slow noise and deflates rho), while constant-mean residuals give 0.05.
Under the alternative this null is conservative (the seasonal signal inflates rho and SD).
Original description of r4c follows.
Revision analysis 4c (Reviewer A-T3 / sine-model significance): does the oscillation LRT survive autocorrelated noise?
Statistic (identical for data and replicates): lambda = 2 [NLL_const - NLL_sine], both at beta_hat = constant-mean gamma
shape MLE of the series being tested (the shape used in the sine fit).
Null 1 (as in the paper): iid gamma, constant mean.
Null 2: constant mean + AR(1) noise in log abundance, lag-1 correlation and variance taken from the residuals about the
fitted sine (rho per 7.2 d, scaled to the actual sampling intervals), i.e. the noise the sine model leaves behind.
Usage: python r4c_lrt_ar1.py pickle n_rep out.jsonl
"""

import sys, json, pickle, numpy
from joblib import Parallel, delayed
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S

fits = pickle.load(open(sys.argv[1], 'rb'))
NREP = int(sys.argv[2])
OUT = sys.argv[3]


def lam(t, x):
    """Likelihood-ratio statistic of the oscillating-mean gamma against the constant-mean gamma for series x at days t."""
    b, _ = S.mle_beta(x)
    nc, _ = S.nll_constant(x, b)
    _, ns, _ = S.fit_sine_gamma(t, x, b)
    return 2 * (nc - ns)


def rep(t, kind, pars, seed):
    """One null replicate (independent gamma or AR(1) about a constant mean) and its likelihood-ratio statistic."""
    rng = numpy.random.default_rng(seed)
    if kind == 'iid':
        b, m = pars
        x = rng.gamma(b, m / b, len(t))
    else:
        rho, sd = pars
        e = numpy.empty(len(t))
        e[0] = rng.normal(0, sd)
        for i in range(1, len(t)):
            r = rho ** ((t[i] - t[i - 1]) / 7.1967)
            e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
        x = numpy.exp(e)
    return lam(t, x)


seed_sequences = numpy.random.SeedSequence(20261026).spawn(42)
for k in range(21):
    for j, dt in enumerate(['DNA', 'RNA']):
        t = numpy.array(fits['data']['days'][dt][k], float)
        y = numpy.array(fits['data']['clr_afd'][dt][k])
        x = numpy.exp(y)
        f, a, ph, m = [fits[p + '_mle'][dt][k] for p in ['freq', 'amp', 'phase', 'param_mean']]
        res = y - y.mean()  # r4f: residuals about the constant mean (r4c used the fitted sine)
        rho = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
        sd = res.std()
        lo = lam(t, x)
        b, _ = S.mle_beta(x)
        seeds = seed_sequences[2 * k + j].spawn(2 * NREP)
        li = Parallel(n_jobs=-1, batch_size=8)(delayed(rep)(t, 'iid', (b, x.mean()), s) for s in seeds[:NREP])
        la = Parallel(n_jobs=-1, batch_size=8)(delayed(rep)(t, 'ar1', (rho, sd), s) for s in seeds[NREP:])
        rec = {
            'asv': k,
            'dtype': dt,
            'lambda': lo,
            'rho': rho,
            'p_iid': (1 + sum(v >= lo for v in li)) / (NREP + 1),
            'p_ar1': (1 + sum(v >= lo for v in la)) / (NREP + 1),
            'q95_iid': float(numpy.percentile(li, 95)),
            'q95_ar1': float(numpy.percentile(la, 95)),
            'max_ar1': float(max(la)),
        }
        open(OUT, 'a').write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
