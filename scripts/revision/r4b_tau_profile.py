"""
Revision analysis 4b (Reviewer A-O2, A-T3): profile-likelihood confidence intervals for the period tau = 2*pi/freq.
For each ASV and data type the NLL is profiled over (A, psi) [K0 analytically] on a fine grid of periods spanning
the fit bounds (70-550 d). 95% CI = set of periods with 2*(NLL_profile - NLL_min) <= 3.84 (may be a union of intervals).
Done twice: with beta_joint (joint MLE of the shape at the fitted mean; the default since 2026-10-26) and with
beta_corrected (shape from the variance of the residuals about the fitted sine).
Usage: python r4b_tau_profile.py start end   -> appends data/revision_tau_profile.jsonl ;  python r4b_tau_profile.py summary
"""

import os, sys, json, pickle, numpy
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as S
import config, sine_parameter_utils

OUT = os.path.join(config.data_directory, 'revision_tau_profile.jsonl')
TAUS = numpy.exp(numpy.linspace(numpy.log(70), numpy.log(550), 160))
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))


def profile(t, x, beta):
    """Profile negative log-likelihood of the oscillation timescale over the grid TAUS (amplitude and phase maximized
    at each value)."""
    mb = (x.min(), x.max())
    out = []
    A = S.GRID_AMP[:, None, None]
    for tau in TAUS:
        f = 2 * numpy.pi / tau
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
        out.append(min(r.fun, nll[ia, ip]))
    return numpy.array(out)


def intervals(prof, thr=3.84):
    """Intervals of the timescale grid inside the likelihood-ratio threshold thr (the confidence set, possibly a union
    of intervals)."""
    ok = 2 * (prof - prof.min()) <= thr
    iv = []
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            iv.append([float(TAUS[i]), float(TAUS[j])])
            i = j + 1
        else:
            i += 1
    return iv


if sys.argv[1] == 'summary':
    R = list({(r['asv'], r['dtype']): r for r in map(json.loads, open(OUT))}.values())
    R.sort(key=lambda r: (r['asv'], r['dtype']))
    print('%-4s %-3s %7s  %-34s %-34s' % ('ASV', 'typ', 'tau_hat', '95% CI (beta_joint)', '95% CI (beta_corrected)'))
    for r in R:
        f = lambda iv: ' U '.join('%d-%d' % (a, b) for a, b in iv) + (' [hits 550]' if iv[-1][1] >= 549 else '')
        print(
            '%-4d %-3s %7.0f  %-34s %-34s'
            % (r['asv'] + 1, r['dtype'], r['tau_mle'], f(r['ci_beta_joint']), f(r['ci_beta_corrected']))
        )
    for k in ['ci_beta_joint', 'ci_beta_corrected']:
        w = [sum(b - a for a, b in r[k]) for r in R]
        print(
            '%s: median total CI width %.0f d; %d/%d multimodal; %d/%d reach the 550 d bound'
            % (k, numpy.median(w), sum(len(r[k]) > 1 for r in R), len(R), sum(r[k][-1][1] >= 549 for r in R), len(R))
        )
    print(
        'tau_mle > 450 d: '
        + ', '.join('ASV%d %s (%.0f)' % (r['asv'] + 1, r['dtype'], r['tau_mle']) for r in R if r['tau_mle'] > 450)
    )
    sys.exit()

for k in range(int(sys.argv[1]), int(sys.argv[2])):
    for dt in ['DNA', 'RNA']:
        t = numpy.array(fits['data']['days'][dt][k], float)
        x = numpy.exp(numpy.array(fits['data']['clr_afd'][dt][k]))
        rec = {'asv': k, 'dtype': dt, 'tau_mle': 2 * numpy.pi / fits['freq_mle'][dt][k]}
        for lab, b in [('beta_joint', fits['beta_joint'][dt][k]), ('beta_corrected', fits['beta_corrected'][dt][k])]:
            pr = profile(t, x, b)
            rec['ci_' + lab] = intervals(pr)
            rec['prof_' + lab] = (pr - pr.min()).round(3).tolist()
        open(OUT, 'a').write(json.dumps(rec) + '\n')
        print(k, dt, rec['tau_mle'], rec['ci_beta_joint'], rec['ci_beta_corrected'], flush=True)
