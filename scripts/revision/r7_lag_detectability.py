"""
Revision analysis 7: can the shared-period fit (r1b, the lag reported in Fig. 2c) detect an rRNA lead at our sampling?

Each simulated dataset has 21 ASVs built from the corrected fits. Per ASV it uses the shared-period amplitudes and
period (revision_shared_period_lag.jsonl), a random phase, and log-scale noise matched to that ASV's residuals:
  log rDNA(t) = A_D sin(w t + psi) + z(t)     + e_D(t)
  log rRNA(t) = A_R sin(w (t+L) + psi) + z(t+L) + e_R(t)          (rRNA leads by L days)
Here z is an Ornstein-Uhlenbeck process shared by rRNA and rDNA, with variance c = r sqrt(vR vD) and correlation time
THETA, and e_D, e_R are independent OU processes (same THETA) with variances vD - c and vR - c. NOISE=white
reproduces the first version, where e_D, e_R were white noise. vD, vR and r are each ASV's residual
variances and residual correlation. With THETA = 13 d this reproduces the observed lag-1 residual autocorrelation
(exp(-7.2/13) = 0.58) and the lag-1 rRNA-rDNA cross-correlation (0.86 * 0.58 = 0.49), and the simulated per-ASV
lag spread can be compared with the observed one (SD 9.3 d). The white-noise version gave 5-6 d (too optimistic). Samples are taken on the study's 123 dates and exponentiated, then fitted with the same
joint gamma shared-period model as r1b. Per dataset: median lag across ASVs, a bootstrap 95% CI of the median, and a
Wilcoxon test. "Detected" means the CI excludes 0 and Wilcoxon P < 0.05, in the direction of L.
Usage: python r7_lag_detectability.py pickle lag_json L n_datasets seed out.jsonl
"""

import os, sys, json, pickle, numpy
from scipy import stats
from scipy.optimize import minimize
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_mle_fast as F

AMP, phase_grid = F.GRID_AMP, F.GRID_PHASE
THETA = float(os.environ.get('THETA', 13.0))
NOISE = os.environ.get('NOISE', 'ou')
# THETA_FILE (e.g. data/revision_ou_residuals.json from r8): use each ASV's own fitted correlation times instead of THETA
# NOISE_SPLIT=1 (with THETA_FILE): the independent components e_D, e_R get the ASV's correlation time of
# xi = residual(rRNA) - residual(rDNA), so that the simulated rRNA:rDNA fluctuations decorrelate as fast as observed
# (lag-1 autocorrelation ~0.16, not ~0.58), and the shared component z gets the correlation time at which the series'
# lag-1 autocorrelation (median spacing) is reproduced: rho_z = mean over rDNA, rRNA of (acf1 v - (v - c) rho_e) / c.
# Without NOISE_SPLIT, e_D and e_R use their own series' value and z their mean.
THETA_FILE = os.environ.get('THETA_FILE')
NOISE_SPLIT = os.environ.get('NOISE_SPLIT') == '1'


def best_given_freq(freq, t, x, beta, mb):  # identical to r1b_shared_period_lag.best_given_freq
    """Best amplitude and phase (grid search, then local refinement) of the oscillating-mean gamma for a fixed angular
    frequency."""
    s = AMP[:, None, None] * numpy.sin(freq * t[None, None, :] + phase_grid[None, :, None])
    e = numpy.exp(-s)
    m = numpy.clip(numpy.mean(x * e, -1), *mb)
    nll = beta * numpy.sum(x * e, -1) / m + beta * (len(x) * numpy.log(m) + numpy.sum(s, -1)) + F._const(x, beta)
    i, j = numpy.unravel_index(numpy.argmin(nll), nll.shape)
    f = lambda th: F._profile_nll([th[0], freq, th[1]], t, x, beta, mb)
    r = minimize(f, [AMP[i], phase_grid[j]], method='L-BFGS-B', bounds=[F.AMP_BOUNDS, (None, None)])
    return r.fun, r.x


def grid_nll(freq, t, x, beta, mb):
    """Smallest negative log-likelihood over the amplitude-phase grid for a fixed angular frequency."""
    s = AMP[:, None, None] * numpy.sin(freq * t[None, None, :] + phase_grid[None, :, None])
    e = numpy.exp(-s)
    m = numpy.clip(numpy.mean(x * e, -1), *mb)
    return numpy.min(
        beta * numpy.sum(x * e, -1) / m + beta * (len(x) * numpy.log(m) + numpy.sum(s, -1)) + F._const(x, beta)
    )


def joint_fit(t, xr, xd):
    # As r1b_shared_period_lag.joint_fit, except that the coarse 400-point frequency scan uses the grid NLL
    # without the L-BFGS-B polish (about 10x faster); the fine scan and the final estimates are polished as in r1b.
    """Fit rRNA and rDNA of one ASV with a single shared frequency; returns (frequency, rRNA amplitude, rRNA phase,
    rDNA amplitude, rDNA phase)."""
    br, _ = F.mle_beta(xr)
    bd, _ = F.mle_beta(xd)
    mbr = (xr.min(), xr.max())
    mbd = (xd.min(), xd.max())
    tot = lambda w: best_given_freq(w, t, xr, br, mbr)[0] + best_given_freq(w, t, xd, bd, mbd)[0]
    grid = numpy.linspace(*F.FREQ_BOUNDS, 400)
    vals = numpy.array([grid_nll(w, t, xr, br, mbr) + grid_nll(w, t, xd, bd, mbd) for w in grid])
    w0 = grid[numpy.argmin(vals)]
    step = grid[1] - grid[0]
    fine = numpy.linspace(max(F.FREQ_BOUNDS[0], w0 - step), min(F.FREQ_BOUNDS[1], w0 + step), 41)
    w = fine[numpy.argmin([tot(v) for v in fine])]
    _, (ar, pr) = best_given_freq(w, t, xr, br, mbr)
    _, (ad, pd) = best_given_freq(w, t, xd, bd, mbd)
    return w, ar, pr, ad, pd


def ou_path(times, var, theta, rng):
    """Ornstein-Uhlenbeck path with variance var and correlation time theta (days) at the given times."""
    o = numpy.argsort(times)
    ts = times[o]
    z = numpy.empty(len(ts))
    z[0] = rng.normal() * numpy.sqrt(var)
    for i in range(1, len(ts)):
        a = numpy.exp(-(ts[i] - ts[i - 1]) / theta)
        z[i] = a * z[i - 1] + rng.normal() * numpy.sqrt(var * (1 - a * a))
    out = numpy.empty(len(ts))
    out[o] = z
    return out


def one_asv(t, prm, L, seed):
    """Simulate one ASV with an rRNA lead of L days and return the shared-period lag estimated from it (days)."""
    rng = numpy.random.default_rng(seed)
    w = 2 * numpy.pi / prm['tau']
    psi = rng.uniform(0, 2 * numpy.pi)
    c = prm['r'] * numpy.sqrt(prm['vR'] * prm['vD'])
    thD, thR = prm.get('thD', THETA), prm.get('thR', THETA)
    thz = prm['thZ'] if NOISE_SPLIT else 0.5 * (thD + thR)
    z = ou_path(numpy.concatenate([t, t + L]), c, thz, rng)
    zD, zR = z[: len(t)], z[len(t) :]
    if NOISE_SPLIT:
        thD = thR = prm['thXi']
    if NOISE == 'white':
        eD = rng.normal(size=len(t)) * numpy.sqrt(max(prm['vD'] - c, 1e-6))
        eR = rng.normal(size=len(t)) * numpy.sqrt(max(prm['vR'] - c, 1e-6))
    else:
        eD = ou_path(t, max(prm['vD'] - c, 1e-6), thD, rng)
        eR = ou_path(t, max(prm['vR'] - c, 1e-6), thR, rng)
    yD = prm['aD'] * numpy.sin(w * t + psi) + zD + eD
    yR = prm['aR'] * numpy.sin(w * (t + L) + psi) + zR + eR
    wf, ar, pr, ad, pd = joint_fit(t, numpy.exp(yR), numpy.exp(yD))
    return float(numpy.angle(numpy.exp(1j * (pr - pd))) / wf)


if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb'))
    lagj = {}
    for line in open(sys.argv[2]):
        r = json.loads(line)
        lagj[r['asv']] = r
    L, nds, seed, out = float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    t = numpy.asarray(P['data']['days']['DNA'][0], float)
    prms = []
    for k in range(len(P['otu_labels'])):
        res = {}
        for dt in ['DNA', 'RNA']:
            tt = numpy.asarray(P['data']['days'][dt][k], float)
            y = numpy.asarray(P['data']['clr_afd'][dt][k])
            res[dt] = (
                y
                - numpy.log(P['param_mean_mle'][dt][k])
                - P['amp_mle'][dt][k] * numpy.sin(P['freq_mle'][dt][k] * tt + P['phase_mle'][dt][k])
            )
        prms.append(
            dict(
                tau=lagj[k + 1]['tau'],
                aD=lagj[k + 1]['amp_dna'],
                aR=lagj[k + 1]['amp_rna'],
                vD=res['DNA'].var(),
                vR=res['RNA'].var(),
                r=stats.pearsonr(res['RNA'], res['DNA'])[0],
            )
        )
    if THETA_FILE:
        th = {(d['asv'], d['dtype']): d['theta_d'] for d in json.load(open(THETA_FILE))}
        ac = {(d['asv'], d['dtype']): d['acf1'] for d in json.load(open(THETA_FILE))}
        DT = numpy.median(numpy.diff(numpy.sort(t)))
        for k, p in enumerate(prms):
            p['thD'], p['thR'], p['thXi'] = th[(k + 1, 'DNA')], th[(k + 1, 'RNA')], th[(k + 1, 'XI')]
            c = p['r'] * numpy.sqrt(p['vR'] * p['vD'])
            re = numpy.exp(-DT / p['thXi'])
            rz = numpy.mean(
                [(ac[(k + 1, dt)] * v - (v - c) * re) / c for dt, v in (('DNA', p['vD']), ('RNA', p['vR']))]
            )
            p['thZ'] = float(-DT / numpy.log(numpy.clip(rz, 0.05, 0.97)))
    ss = numpy.random.SeedSequence([seed, int(L * 100)])
    for d in range(nds):
        seeds = ss.spawn(len(prms))
        lags = numpy.array(Parallel(n_jobs=-1)(delayed(one_asv)(t, p, L, s) for p, s in zip(prms, seeds)))
        rng = numpy.random.default_rng(d)
        boot = [numpy.median(rng.choice(lags, len(lags))) for _ in range(5000)]
        lo, hi = numpy.percentile(boot, [2.5, 97.5])
        pw = stats.wilcoxon(lags).pvalue
        rec = dict(
            L=L, median=float(numpy.median(lags)), lo=float(lo), hi=float(hi), p=float(pw), lags=lags.round(2).tolist()
        )
        open(out, 'a').write(json.dumps(rec) + '\n')
        print(json.dumps({k: rec[k] for k in ['L', 'median', 'lo', 'hi', 'p']}), flush=True)
