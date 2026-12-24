"""
Revision analysis 4g: higher-resolution P-values for the calibrated AR(1)-null LRT (r4f).
r4f used 200 replicates, so P cannot go below 1/201 and BH across 42 tests cannot go below ~0.08 for the strongest
series. Here the AR(1) branch alone is rerun with N replicates for every series with r4f P_ar1 < 0.15 (the others
cannot reach BH significance). Same statistic and null as r4f (AR(1) parameters from residuals about the constant mean).
Usage: python r4g_lrt_ar1_const_hires.py pickle r4f.jsonl n_rep out.jsonl
"""

import sys, os, json, pickle, numpy
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S

fits = pickle.load(open(sys.argv[1], 'rb'))
prev = [json.loads(l) for l in open(sys.argv[2])]
NREP = int(sys.argv[3])
OUT = sys.argv[4]


def lam(t, x):
    """Likelihood-ratio statistic of the oscillating-mean gamma against the constant-mean gamma for series x at days t."""
    b, _ = S.mle_beta(x)
    nc, _ = S.nll_constant(x, b)
    _, ns, _ = S.fit_sine_gamma(t, x, b)
    return 2 * (nc - ns)


def rep(t, rho, sd, seed):
    """One AR(1)-about-a-constant-mean replicate and its likelihood-ratio statistic."""
    rng = numpy.random.default_rng(seed)
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    return lam(t, numpy.exp(e))


done = {(r['asv'], r['dtype']) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
seed_sequences = numpy.random.SeedSequence(20261027).spawn(42)
for r in prev:
    k, dt = r['asv'], r['dtype']
    if r['p_ar1'] >= 0.15 or (k, dt) in done:
        continue
    t = numpy.array(fits['data']['days'][dt][k], float)
    y = numpy.array(fits['data']['clr_afd'][dt][k])
    res = y - y.mean()
    rho = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
    sd = res.std()
    lo = lam(t, numpy.exp(y))
    la = Parallel(n_jobs=-1, batch_size=16)(delayed(rep)(t, rho, sd, s) for s in seed_sequences[2 * k + (dt == 'RNA')].spawn(NREP))
    rec = {
        'asv': k,
        'dtype': dt,
        'lambda': lo,
        'rho': rho,
        'n_rep': NREP,
        'p_ar1': (1 + sum(v >= lo for v in la)) / (NREP + 1),
        'q95_ar1': float(numpy.percentile(la, 95)),
    }
    open(OUT, 'a').write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)
