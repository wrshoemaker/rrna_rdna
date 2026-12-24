"""
Revision analysis 1b (Reviewer C-1): seasonal rRNA-rDNA lag with a SHARED period.

For each ASV, rRNA and rDNA are fitted jointly: one angular frequency, separate
amplitude, phase, mean and shape for each data type (same gamma likelihood and
bounds as sine_mle_fast). With a shared period the phase difference is a
well-defined time lag: lag = (psi_rRNA - psi_rDNA) / freq  (positive = rRNA earlier).
A model-free check: the lag maximizing the cross-correlation of the CLR series.
"""

import os, sys, pickle, numpy
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as F

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
fits = pickle.load(open(os.path.join(DATA, 'param_otu_mle_dict.pickle'), 'rb'))
n = len(fits['otu_labels'])
AMP = F.GRID_AMP
phase_grid = F.GRID_PHASE


def best_given_freq(freq, t, x, beta, mb):
    # grid over (amp, phase) with K0 profiled, then polish (amp, phase)
    """Best amplitude and phase (grid search, then local refinement) of the oscillating-mean gamma for a fixed angular
    frequency; returns (negative log-likelihood, parameters)."""
    s = AMP[:, None, None] * numpy.sin(freq * t[None, None, :] + phase_grid[None, :, None])
    e = numpy.exp(-s)
    m = numpy.clip(numpy.mean(x * e, -1), *mb)
    nll = beta * numpy.sum(x * e, -1) / m + beta * (len(x) * numpy.log(m) + numpy.sum(s, -1)) + F._const(x, beta)
    i, j = numpy.unravel_index(numpy.argmin(nll), nll.shape)
    f = lambda th: F._profile_nll([th[0], freq, th[1]], t, x, beta, mb)
    r = minimize(f, [AMP[i], phase_grid[j]], method='L-BFGS-B', bounds=[F.AMP_BOUNDS, (None, None)])
    return r.fun, r.x


def joint_fit(t, xr, xd):
    """Fit rRNA and rDNA of one ASV with a single shared frequency and separate amplitudes and phases; returns
    (frequency, rRNA amplitude, rRNA phase, rDNA amplitude, rDNA phase)."""
    br, _ = F.mle_beta(xr)
    bd, _ = F.mle_beta(xd)
    mbr = (xr.min(), xr.max())
    mbd = (xd.min(), xd.max())
    tot = lambda w: best_given_freq(w, t, xr, br, mbr)[0] + best_given_freq(w, t, xd, bd, mbd)[0]
    grid = numpy.linspace(*F.FREQ_BOUNDS, 400)
    vals = numpy.array([tot(w) for w in grid])
    w0 = grid[numpy.argmin(vals)]
    step = grid[1] - grid[0]
    fine = numpy.linspace(max(F.FREQ_BOUNDS[0], w0 - step), min(F.FREQ_BOUNDS[1], w0 + step), 41)
    w = fine[numpy.argmin([tot(v) for v in fine])]
    _, (ar, pr) = best_given_freq(w, t, xr, br, mbr)
    _, (ad, pd) = best_given_freq(w, t, xd, bd, mbd)
    return w, ar, pr, ad, pd


OUT = os.path.join(DATA, 'revision_shared_period_lag.jsonl')
import json

SUMMARY = len(sys.argv) > 1 and sys.argv[1] == 'summary'
ks = [] if SUMMARY else (range(int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else range(n))
rows = []
for k in ks:
    t = numpy.asarray(fits['data']['days']['RNA'][k], float)
    cr = numpy.asarray(fits['data']['clr_afd']['RNA'][k])
    cd = numpy.asarray(fits['data']['clr_afd']['DNA'][k])
    w, ar, pr, ad, pd = joint_fit(t, numpy.exp(cr), numpy.exp(cd))
    dpsi = numpy.angle(numpy.exp(1j * (pr - pd)))
    lag = dpsi / w
    # model-free: cross-correlation of the CLR series (sample index ~ 7.2 d), lags -8..8 samples
    a = (cd - cd.mean()) / cd.std()
    b = (cr - cr.mean()) / cr.std()
    L = range(-8, 9)
    cc = [numpy.mean(a[l:] * b[: len(b) - l]) if l >= 0 else numpy.mean(a[:l] * b[-l:]) for l in L]  # l>0: rRNA earlier
    rows.append((k + 1, 2 * numpy.pi / w, ar, ad, dpsi, lag, list(L)[int(numpy.argmax(cc))] * 7.197))
    json.dump(
        dict(asv=k + 1, tau=rows[-1][1], amp_rna=ar, amp_dna=ad, dpsi=dpsi, lag_days=lag, ccf_lag_days=rows[-1][6]),
        open(OUT, 'a'),
    )
    open(OUT, 'a').write('\n')
    print(
        'ASV %2d: shared tau %4.0f d  dpsi %+.3f rad  lag %+6.1f d  | CCF peak lag %+5.1f d'
        % (rows[-1][0], rows[-1][1], dpsi, lag, rows[-1][6]),
        flush=True,
    )

if not SUMMARY and len(sys.argv) > 2:
    sys.exit(0)
R = [json.loads(l) for l in open(OUT)]
R = list({r['asv']: r for r in R}.values())
n = len(R)
lag = numpy.array([r['lag_days'] for r in R])
ccf = numpy.array([r['ccf_lag_days'] for r in R])
print(
    '\nShared-period fits: rRNA lead median %+.1f d (IQR %+.1f to %+.1f), positive %d/%d, Wilcoxon P = %.3g'
    % (numpy.median(lag), *numpy.percentile(lag, [25, 75]), (lag > 0).sum(), n, stats.wilcoxon(lag).pvalue)
)
print(
    'CCF peak lag:        median %+.1f d, positive %d, zero %d, negative %d (of %d)'
    % (numpy.median(ccf), (ccf > 0).sum(), (ccf == 0).sum(), (ccf < 0).sum(), n)
)
