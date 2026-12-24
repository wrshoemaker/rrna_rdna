"""
Revision analysis 4k (Reviewer A-O2): confidence intervals for the oscillation timescale tau under
autocorrelated fluctuations (parametric AR(1) bootstrap), as a robustness check on the profile-likelihood
intervals of r4b_tau_profile.py, which assume independent gamma fluctuations.

For each ASV and data type:
  log mean      mu(t) = ln K0 + A sin(omega t + psi)        (fitted MLE, param_otu_mle_dict.pickle)
  residuals     e(t)  = ln x(t) - mu(t), centered
  AR(1) noise   lag-1 correlation rho (per median sampling interval, scaled to the actual intervals) and SD of e(t)
  replicate     x*(t) = exp(mu(t) + mean(e) + e*(t)),   e* ~ AR(1)(rho, SD)
  refit         tau* = 2 pi / omega* from sine_mle_fast.fit_sine_gamma (same grid, bounds and polishing as the data)
95% CI = 2.5-97.5 percentiles of tau*. The MLEs of (K0, A, omega, psi) do not depend on the gamma shape, so the
refit uses the constant-mean shape MLE of each replicate.
Residuals are taken about the fitted sine (the model under which the interval is computed). r4e showed that the
fitted sine absorbs some slow noise, so rho is if anything underestimated and these intervals are a lower bound
on the effect of autocorrelation.

Usage: python r4k_tau_ar1_bootstrap.py start end n_rep    -> appends data/revision_tau_ar1_boot.jsonl
       python r4k_tau_ar1_bootstrap.py summary
"""

import os, sys, json, pickle, numpy
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S
import config, sine_parameter_utils

OUT = os.path.join(config.data_directory, 'revision_tau_ar1_boot.jsonl')
PROF = os.path.join(config.data_directory, 'revision_tau_profile.jsonl')


def one(t, mu, emean, rho, sd, dt0, seed):
    """One parametric-bootstrap replicate: fitted oscillation plus AR(1) noise, refitted; returns the re-estimated
    timescale (days)."""
    rng = numpy.random.default_rng(seed)
    e = numpy.empty(len(t))
    e[0] = rng.normal(0, sd)
    for i in range(1, len(t)):
        r = rho ** ((t[i] - t[i - 1]) / dt0)
        e[i] = r * e[i - 1] + rng.normal(0, sd * numpy.sqrt(1 - r * r))
    x = numpy.exp(mu + emean + e)
    b, _ = S.mle_beta(x)
    p, _, _ = S.fit_sine_gamma(t, x, b)
    return 2 * numpy.pi / p['freq']


if sys.argv[1] == 'summary':
    B = {(r['asv'], r['dtype']): r for r in map(json.loads, open(OUT))}
    Pr = {(r['asv'], r['dtype']): r for r in map(json.loads, open(PROF))}
    ratio, ok_half = [], []
    print('%-4s %-3s %5s %6s  %-22s %-30s' % ('ASV', 'typ', 'rho', 'tau', 'AR(1) boot 95% CI', 'profile 95% CI (iid)'))
    for key in sorted(B):
        r = B[key]
        pr = Pr[key]
        wp = sum(b - a for a, b in pr['ci_beta_joint'])
        wb = r['ci'][1] - r['ci'][0]
        ratio.append(wb / max(wp, 1.0))
        if 150 < r['tau_mle'] < 230:
            ok_half.append(r['ci'][1] < 300)
        print(
            '%-4d %-3s %5.2f %6.0f  %-22s %-30s'
            % (
                key[0] + 1,
                key[1],
                r['rho'],
                r['tau_mle'],
                '%d-%d' % tuple(r['ci']),
                ' U '.join('%d-%d' % (a, b) for a, b in pr['ci_beta_joint']),
            )
        )
    print(
        'n=%d; median width ratio boot/profile %.2f (IQR %.2f-%.2f)'
        % (len(ratio), numpy.median(ratio), *numpy.percentile(ratio, [25, 75]))
    )
    print('semi-annual fits (150-230 d) whose bootstrap CI stays below 300 d: %d/%d' % (sum(ok_half), len(ok_half)))
    sys.exit()

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
start, end, NREP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
seed_sequences = numpy.random.SeedSequence(20261029).spawn(42)
done = set()
if os.path.exists(OUT):
    done = {(r['asv'], r['dtype']) for r in map(json.loads, open(OUT))}
for k in range(start, end):
    for j, dt in enumerate(['DNA', 'RNA']):
        if (k, dt) in done:
            continue
        t = numpy.array(fits['data']['days'][dt][k], float)
        y = numpy.array(fits['data']['clr_afd'][dt][k])
        f, a, ph, m = [fits[p + '_mle'][dt][k] for p in ['freq', 'amp', 'phase', 'param_mean']]
        mu = numpy.log(m) + a * numpy.sin(f * t + ph)
        res = y - mu
        emean = res.mean()
        res = res - emean
        rho = max(numpy.corrcoef(res[:-1], res[1:])[0, 1], 0.0)
        sd = res.std()
        dt0 = numpy.median(numpy.diff(t))
        seeds = seed_sequences[2 * k + j].spawn(NREP)
        taus = Parallel(n_jobs=-1, batch_size=4)(delayed(one)(t, mu, emean, rho, sd, dt0, s) for s in seeds)
        taus = numpy.array(taus)
        rec = {
            'asv': k,
            'dtype': dt,
            'tau_mle': 2 * numpy.pi / f,
            'rho': float(rho),
            'sd': float(sd),
            'n_rep': NREP,
            'ci': [float(numpy.percentile(taus, 2.5)), float(numpy.percentile(taus, 97.5))],
            'taus': [round(float(v), 2) for v in taus],
        }
        open(OUT, 'a').write(json.dumps(rec) + '\n')
        print(k + 1, dt, '%.0f' % rec['tau_mle'], '%.0f-%.0f' % tuple(rec['ci']), flush=True)
