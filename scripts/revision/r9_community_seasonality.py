"""
Revision analysis 9: is there seasonality at the level of the community, even though individual series are underpowered
under the calibrated AR(1) null (r4f/r4g: 17 of 42 series P < 0.05, none after BH)?
Two tests, both under the same null as r4f (log abundance = constant mean + Gaussian AR(1) noise, lag-1 correlation and
variance from the residuals about the constant mean, at the study's sampling dates):
 1) combination of the 42 calibrated P-values: Fisher (assumes independent series), and the Cauchy combination test
    (Liu & Xie 2020, JASA) and Simes test, which remain valid when the series are dependent;
 2) clustering of fitted periods at one year: the number of series whose fitted tau_env lies in 300-430 d, compared with
    its null distribution obtained by fitting the oscillating-mean gamma (sine_mle_fast.fit_sine_gamma, as for the data)
    to N_SIM AR(1)-null replicates per series. Series treated as independent (Poisson-binomial); also per data type.
Modes:  sim   -> append null fitted periods to data/revision_null_tau.jsonl (resumable; one line per series x replicate block)
        summary -> print the tests and write data/revision_community_seasonality.json
Usage:  python r9_community_seasonality.py sim N_SIM [n_jobs]  |  python r9_community_seasonality.py summary
"""

import os, sys, json, pickle, numpy, time
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config, sine_parameter_utils, sine_mle_fast as S

data_dir = config.data_directory
OUT = os.path.join(data_dir, 'revision_null_tau.jsonl')
BAND = (300.0, 430.0)
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
SERIES = [(k, dt) for dt in ['DNA', 'RNA'] for k in range(len(fits['otu_labels']))]


def null_tau(t, rho, sd, seed):
    """Timescale (days) fitted by the oscillating-mean gamma to one AR(1) series without seasonality (lag-1 correlation
    rho, SD sd)."""
    rng = numpy.random.default_rng(seed)
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / 7.1967)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    x = numpy.exp(e)
    b, _ = S.mle_beta(x)
    p, _, _ = S.fit_sine_gamma(t, x, b)
    return 2 * numpy.pi / p['freq']


if __name__ == '__main__' and sys.argv[1] == 'sim':
    from joblib import Parallel, delayed

    nsim = int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else -1
    t0 = time.time()
    have = {}
    if os.path.exists(OUT):
        for r in map(json.loads, open(OUT)):
            have[(r['asv'], r['dtype'])] = have.get((r['asv'], r['dtype']), 0) + len(r['tau'])
    for i, (k, dt) in enumerate(SERIES):
        n0 = have.get((k, dt), 0)
        if n0 >= nsim:
            continue
        t = numpy.array(fits['data']['days'][dt][k], float)
        y = numpy.array(fits['data']['clr_afd'][dt][k])  # same null as r4f/r4g
        res = y - y.mean()
        rho = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
        sd = res.std()
        seeds = numpy.random.SeedSequence([20261104, i, n0]).spawn(nsim - n0)
        taus = Parallel(n_jobs=nj)(delayed(null_tau)(t, rho, sd, s) for s in seeds)
        open(OUT, 'a').write(json.dumps(dict(asv=k, dtype=dt, tau=[float(v) for v in taus])) + '\n')
        print(k, dt, '%.0f s' % (time.time() - t0), flush=True)

if __name__ == '__main__' and sys.argv[1] == 'summary':
    cal = {
        (r['asv'], r['dtype']): r for r in map(json.loads, open(os.path.join(data_dir, 'revision_lrt_ar1_calibrated.jsonl')))
    }
    p = numpy.array([cal[s]['p_ar1_calibrated'] for s in SERIES])
    fisher = stats.chi2.sf(-2 * numpy.sum(numpy.log(p)), 2 * len(p))
    cauchy = stats.cauchy.sf(numpy.mean(numpy.tan((0.5 - p) * numpy.pi)))
    ps = numpy.sort(p)
    simes = min(1.0, numpy.min(len(ps) * ps / numpy.arange(1, len(ps) + 1)))
    out = dict(
        n_series=len(p),
        n_p05=int((p < 0.05).sum()),
        fisher_p=float(fisher),
        cauchy_p=float(cauchy),
        simes_p=float(simes),
    )
    for dt in ['DNA', 'RNA']:
        q = numpy.array([cal[(k, d)]['p_ar1_calibrated'] for k, d in SERIES if d == dt])
        out['cauchy_p_' + dt] = float(stats.cauchy.sf(numpy.mean(numpy.tan((0.5 - q) * numpy.pi))))
    nt = {}
    for r in map(json.loads, open(OUT)) if os.path.exists(OUT) else []:
        nt.setdefault((r['asv'], r['dtype']), []).extend(r['tau'])
    if len(nt) == len(SERIES):
        obs_tau = numpy.array([2 * numpy.pi / fits['freq_mle'][dt][k] for k, dt in SERIES])
        inb = (obs_tau >= BAND[0]) & (obs_tau <= BAND[1])
        pnull = numpy.array(
            [numpy.mean((numpy.array(nt[s]) >= BAND[0]) & (numpy.array(nt[s]) <= BAND[1])) for s in SERIES]
        )

        def pb_sf(pr, m):  # P(count >= m) for a Poisson-binomial
            dist = numpy.zeros(len(pr) + 1)
            dist[0] = 1
            for q in pr:
                dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
                dist[0] *= 1 - q
            return float(dist[m:].sum())

        out.update(
            n_sim_per_series=int(min(len(v) for v in nt.values())),
            annual_obs=int(inb.sum()),
            annual_null_mean=float(pnull.sum()),
            annual_null_p=pb_sf(pnull, int(inb.sum())),
            annual_null_frac_median=float(numpy.median(pnull)),
        )
        for dt in ['DNA', 'RNA']:
            m = numpy.array([d == dt for _, d in SERIES])
            out['annual_obs_' + dt] = int(inb[m].sum())
            out['annual_null_mean_' + dt] = float(pnull[m].sum())
            out['annual_null_p_' + dt] = pb_sf(pnull[m], int(inb[m].sum()))
        semi = (obs_tau >= 150) & (obs_tau <= 230)
        psemi = numpy.array([numpy.mean((numpy.array(nt[s]) >= 150) & (numpy.array(nt[s]) <= 230)) for s in SERIES])
        out.update(
            semiannual_obs=int(semi.sum()),
            semiannual_null_mean=float(psemi.sum()),
            semiannual_null_p=pb_sf(psemi, int(semi.sum())),
        )
        nA = len(fits['otu_labels'])
        both = numpy.array([inb[k] and inb[nA + k] for k in range(nA)])
        pboth = pnull[:nA] * pnull[nA:]
        out.update(
            asv_annual_both_obs=int(both.sum()),
            asv_annual_both_null_mean=float(pboth.sum()),
            asv_annual_both_null_p=pb_sf(pboth, int(both.sum())),
        )
        alltau = numpy.concatenate([nt[s] for s in SERIES])
        out['null_tau_quantiles'] = [float(v) for v in numpy.percentile(alltau, [5, 25, 50, 75, 95])]
    json.dump(out, open(os.path.join(data_dir, 'revision_community_seasonality.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
