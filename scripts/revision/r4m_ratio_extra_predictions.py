"""
Revision analysis 4m: two further tests of the rRNA:rDNA predictions of Fig. 3 (same model as r4l and Fig. 3e).
1) Seasonal amplitude of rRNA:rDNA, per ASV.  A sinusoid is fitted by least squares to phi(t) (period free on a grid of
   90-800 d); the same fit is applied to 300 series simulated under each prediction (r4l.simulate: independent = random
   phases and independent fluctuations; correlated = fitted phases and fluctuations correlated as the residuals), giving the
   predicted distribution of the fitted amplitude, noise included.
2) Out-of-sample prediction.  rRNA and rDNA are fitted separately (oscillating-mean gamma, joint MLE of the shape) on the
   first 60% of the dates; r_hat and the lag-1 autocorrelation of xi are estimated from the training residuals.  The
   distribution and autocorrelation of phi on the remaining 40% of the dates are then predicted without using them.
Output: data/revision_ratio_extra_predictions.json.   Usage: python r4m_ratio_extra_predictions.py   (from scripts/revision)
"""

import os, sys, json, pickle, numpy
from scipy import stats, optimize
from scipy.special import polygamma

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..'))
sys.path.insert(0, here)
import config, sine_parameter_utils, sine_mle_fast as F
import r4l_phi_distribution_oscillating as r4l

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
N_ASV = len(fits['otu_labels'])
rng = numpy.random.default_rng(20261222)
PERIODS = numpy.linspace(90, 800, 300)
OMEGAS = 2 * numpy.pi / PERIODS
TRAIN_FRAC = 0.6


def sine_amplitude(t, Y):
    """Least-squares sinusoid (free period on the grid) fitted to each row of Y; returns amplitudes."""
    Y = numpy.atleast_2d(Y)
    Y = Y - Y.mean(1, keepdims=True)
    best_rss = numpy.full(len(Y), numpy.inf)
    best_amp = numpy.zeros(len(Y))
    for w in OMEGAS:
        X = numpy.column_stack([numpy.sin(w * t), numpy.cos(w * t), numpy.ones_like(t)])
        coef, *_ = numpy.linalg.lstsq(X, Y.T, rcond=None)
        rss = ((Y.T - X @ coef) ** 2).sum(0)
        better = rss < best_rss
        best_rss[better] = rss[better]
        best_amp[better] = numpy.hypot(coef[0], coef[1])[better]
    return best_amp


def acov(z, L):
    """Sample autocovariance of z at lag L (in samples)."""
    z = z - z.mean()
    return numpy.mean(z[L:] * z[: len(z) - L]) if L else numpy.mean(z * z)


def fit_series(t, y):
    """Oscillating-mean gamma fit to exp(y): returns ln K(t) parameters and the joint shape."""
    x = numpy.exp(y)
    b0, _ = F.mle_beta(x)
    par, _, _ = F.fit_sine_gamma(t, x, b0)
    b, _ = F.mle_beta_given_mean(x, F.fitted_mean(t, par))
    return dict(m=numpy.log(par['param_mean']), A=par['amp'], w=par['freq'], psi=par['phase'], b=b)


def lnK(par, t):
    """Fitted log carrying capacity m + A sin(w t + psi) at days t."""
    return par['m'] + par['A'] * numpy.sin(par['w'] * t + par['psi'])


amp_rows, oos_rows = [], []
for k in range(N_ASV):
    t = numpy.asarray(fits['data']['days']['DNA'][k], float)
    phi, phi_ind, phi_dep, r_hat, rho = r4l.simulate(k, n_rep=300)
    a_obs = float(sine_amplitude(t, phi)[0])
    a_ind = sine_amplitude(t, phi_ind)
    a_dep = sine_amplitude(t, phi_dep)
    amp_rows.append(
        dict(
            asv=k + 1,
            obs=a_obs,
            ind_median=float(numpy.median(a_ind)),
            ind_lo=float(numpy.percentile(a_ind, 2.5)),
            ind_hi=float(numpy.percentile(a_ind, 97.5)),
            dep_median=float(numpy.median(a_dep)),
            dep_lo=float(numpy.percentile(a_dep, 2.5)),
            dep_hi=float(numpy.percentile(a_dep, 97.5)),
        )
    )

    # out-of-sample
    y = {dt: numpy.asarray(fits['data']['clr_afd'][dt][k], float) for dt in ['DNA', 'RNA']}
    o = numpy.argsort(t)
    t = t[o]
    y = {dt: v[o] for dt, v in y.items()}
    ntr = int(round(TRAIN_FRAC * len(t)))
    tr, te = slice(0, ntr), slice(ntr, None)
    par = {dt: fit_series(t[tr], y[dt][tr]) for dt in y}
    eps = {dt: y[dt][tr] - lnK(par[dt], t[tr]) for dt in y}
    r_tr = numpy.corrcoef(eps['RNA'], eps['DNA'])[0, 1]
    xi = eps['RNA'] - eps['DNA']
    xi = xi - xi.mean()
    a_xi = max(numpy.sum(xi[1:] * xi[:-1]) / numpy.sum(xi * xi), 0.0)
    bR, bD = par['RNA']['b'], par['DNA']['b']
    f = lambda c: r4l.corr_of_logs(bR, bD, c) - r_tr
    rho_tr = optimize.brentq(f, -0.999, 0.999, xtol=1e-4) if f(-0.999) < 0 < f(0.999) else numpy.sign(r_tr) * 0.999
    tt = t[te]
    n = len(tt)
    phi_te = y['RNA'][te] - y['DNA'][te]
    lkR, lkD = lnK(par['RNA'], tt), lnK(par['DNA'], tt)
    Z1 = rng.standard_normal((2000, n))
    Z2 = rho_tr * Z1 + numpy.sqrt(1 - rho_tr**2) * rng.standard_normal((2000, n))
    sim_dep = (lkR + r4l.log_gamma_unit_mean(bR, stats.norm.cdf(Z2))) - (
        lkD + r4l.log_gamma_unit_mean(bD, stats.norm.cdf(Z1))
    )
    pR_ = rng.uniform(-numpy.pi, numpy.pi, (2000, 1))
    pD_ = rng.uniform(-numpy.pi, numpy.pi, (2000, 1))
    sim_ind = (
        par['RNA']['m']
        + par['RNA']['A'] * numpy.sin(par['RNA']['w'] * tt + pR_)
        + r4l.log_gamma_unit_mean(bR, rng.uniform(size=(2000, n)))
    ) - (
        par['DNA']['m']
        + par['DNA']['A'] * numpy.sin(par['DNA']['w'] * tt + pD_)
        + r4l.log_gamma_unit_mean(bD, rng.uniform(size=(2000, n)))
    )
    # autocorrelation on the test dates (lags in samples, converted with the sampling interval)
    n_lag = 31
    lags = numpy.arange(n_lag)
    dt_s = 7.1967
    xd = lags * dt_s
    obs_acf = numpy.array([acov(phi_te, L) for L in lags]) / acov(phi_te, 0)
    dd = lkR - lkD
    d_lag = numpy.array([acov(dd, L) for L in lags])
    psR, psD = float(polygamma(1, bR)), float(polygamma(1, bD))
    var_dep = psR + psD - 2 * r_tr * numpy.sqrt(psR * psD)
    pred_dep = (d_lag + var_dep * a_xi**lags) / (d_lag[0] + var_dep)
    AR, AD, wR, wD = par['RNA']['A'], par['DNA']['A'], par['RNA']['w'], par['DNA']['w']
    pred_ind = (AR**2 / 2 * numpy.cos(wR * xd) + AD**2 / 2 * numpy.cos(wD * xd)) / ((AR**2 + AD**2) / 2 + psR + psD)
    pred_ind[0] = 1
    m, s = phi_te.mean(), phi_te.std()
    oos_rows.append(
        dict(
            asv=k + 1,
            n_train=ntr,
            n_test=n,
            r_train=float(r_tr),
            a_xi_train=float(a_xi),
            period_train_rna=float(2 * numpy.pi / wR),
            period_train_dna=float(2 * numpy.pi / wD),
            z_obs=((phi_te - m) / s).tolist(),
            z_ind=((sim_ind.ravel()[:20000] - m) / s).tolist(),
            z_dep=((sim_dep.ravel()[:20000] - m) / s).tolist(),
            mean_obs=float(m),
            mean_pred_dep=float(sim_dep.mean()),
            var_obs=float(phi_te.var(ddof=1)),
            var_ind=float(sim_ind.var()),
            var_dep=float(sim_dep.var()),
            lag_days=xd.tolist(),
            acf_obs=obs_acf.tolist(),
            acf_ind=pred_ind.tolist(),
            acf_dep=pred_dep.tolist(),
            ks_D_dep=float(stats.ks_2samp(phi_te, sim_dep.ravel()[:20000]).statistic),
            ks_D_ind=float(stats.ks_2samp(phi_te, sim_ind.ravel()[:20000]).statistic),
        )
    )
    print(
        'ASV %d: amp obs %.2f, dep %.2f, ind %.2f | oos periods rRNA %.0f rDNA %.0f d, r %.2f, var ratio dep %.2f ind %.2f'
        % (
            k + 1,
            a_obs,
            numpy.median(a_dep),
            numpy.median(a_ind),
            2 * numpy.pi / wR,
            2 * numpy.pi / wD,
            r_tr,
            oos_rows[-1]['var_dep'] / oos_rows[-1]['var_obs'],
            oos_rows[-1]['var_ind'] / oos_rows[-1]['var_obs'],
        )
    )

out = os.path.join(config.data_directory, 'revision_ratio_extra_predictions.json')
json.dump(dict(amplitude=amp_rows, out_of_sample=oos_rows, train_fraction=TRAIN_FRAC), open(out, 'w'))
print(out)
inside = lambda key: sum(r[key + '_lo'] <= r['obs'] <= r[key + '_hi'] for r in amp_rows)
print(
    'amplitude: observed within the predicted 95%% range for %d (correlated) and %d (independent) of %d ASVs'
    % (inside('dep'), inside('ind'), N_ASV)
)
print(
    'out of sample: median var ratio dep %.2f ind %.2f; median KS D dep %.2f ind %.2f'
    % (
        numpy.median([r['var_dep'] / r['var_obs'] for r in oos_rows]),
        numpy.median([r['var_ind'] / r['var_obs'] for r in oos_rows]),
        numpy.median([r['ks_D_dep'] for r in oos_rows]),
        numpy.median([r['ks_D_ind'] for r in oos_rows]),
    )
)
