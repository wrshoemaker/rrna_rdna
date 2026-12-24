"""
Revision analysis 4h: power of the calibrated AR(1)-null oscillation test (r4f/r4g).
The calibrated null takes the AR(1) parameters from residuals about the constant mean. When a seasonal signal is
present it inflates those parameters, so the test loses power. This script measures how much.
Simulated log abundance = A sin(2 pi t / tau + psi) + AR(1) noise (lag-1 correlation rho per 7.2 d, SD sd, scaled to
the real sampling intervals), at the study's 123 dates, exponentiated; then the r4f test with NREP null replicates.
Modes:
  grid    : tau = 365 d, rho = 0.6, sd = 0.82 (median residual values about the fitted sines), A on a grid,
            n_series per amplitude.
  observed: each of the 42 fitted series, simulated n_series times from its own A, tau, and its residual rho and SD
            about the sine (taken as the true noise; that rho is somewhat deflated, so power here is slightly optimistic).
Usage: python r4h_ar1_power.py pickle mode n_series n_rep seed out.jsonl
"""

import sys, os, json, pickle, numpy
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sine_mle_fast as S


def lam(t, x):  # identical to r4c/r4f
    """Likelihood-ratio statistic of the oscillating-mean gamma against the constant-mean gamma for series x at days t."""
    b, _ = S.mle_beta(x)
    nc, _ = S.nll_constant(x, b)
    _, ns, _ = S.fit_sine_gamma(t, x, b)
    return 2 * (nc - ns)


def ar1(t, rho, sd, rng):
    """AR(1) series with lag-1 correlation rho per 7.2 days and stationary SD sd at days t."""
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    return e


def null_rep(t, rho, sd, seed):
    """One AR(1) null replicate and its likelihood-ratio statistic."""
    return lam(t, numpy.exp(ar1(t, rho, sd, numpy.random.default_rng(seed))))


def one(t, A, tau, rho, sd, nrep, seed):
    """Power of the calibrated test for one simulated oscillation (amplitude A, timescale tau) with AR(1) noise."""
    ss = numpy.random.SeedSequence(seed)
    rng = numpy.random.default_rng(ss.spawn(1)[0])
    y = A * numpy.sin(2 * numpy.pi * t / tau + rng.uniform(0, 2 * numpy.pi)) + ar1(t, rho, sd, rng)
    lo = lam(t, numpy.exp(y))
    res = y - y.mean()
    rc = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
    sc = res.std()  # r4f null
    la = [null_rep(t, rc, sc, s) for s in ss.spawn(nrep + 1)[1:]]
    return dict(
        A=A, tau=tau, rho=rho, sd=sd, rho_null=rc, sd_null=sc, lam=lo, p=(1 + sum(v >= lo for v in la)) / (nrep + 1)
    )


if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb'))
    mode, NS, NREP, SEED, OUT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    t = numpy.asarray(P['data']['days']['DNA'][0], float)
    jobs = []
    if mode == 'grid':
        for A in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            jobs += [dict(A=A, tau=365.0, rho=0.6, sd=0.82, tag='grid') for _ in range(NS)]
    else:
        for dt in ['DNA', 'RNA']:
            for k in range(len(P['otu_labels'])):
                tt = numpy.asarray(P['data']['days'][dt][k], float)
                y = numpy.asarray(P['data']['clr_afd'][dt][k])
                f, a, ph, m = [P[p + '_mle'][dt][k] for p in ['freq', 'amp', 'phase', 'param_mean']]
                res = y - (numpy.log(m) + a * numpy.sin(f * tt + ph))
                res -= res.mean()
                jobs += [
                    dict(
                        A=float(a),
                        tau=float(2 * numpy.pi / f),
                        rho=max(float(numpy.corrcoef(res[:-1], res[1:])[0, 1]), 0.0),
                        sd=float(res.std()),
                        tag='%d_%s' % (k, dt),
                    )
                    for _ in range(NS)
                ]
    seeds = numpy.random.SeedSequence(SEED).generate_state(len(jobs))
    recs = Parallel(n_jobs=-1, batch_size=1)(
        delayed(one)(t, j['A'], j['tau'], j['rho'], j['sd'], NREP, int(s)) for j, s in zip(jobs, seeds)
    )
    with open(OUT, 'w') as f:
        for j, r in zip(jobs, recs):
            r['tag'] = j['tag']
            f.write(json.dumps(r) + '\n')
    print('wrote', len(recs), 'records to', OUT)
