"""
Revision analysis 4l (Fig. 3b): distribution of phi = ln(rRNA/rDNA) within ASVs predicted from the SAME model as the
autocorrelation prediction of Fig. 3c, i.e. from the separate rRNA and rDNA fits with oscillating means:
  ln K^dt(t) = ln K0^dt + A^dt sin(w^dt t + psi^dt),  exp(c^dt(t)) ~ Gamma(shape beta^dt, mean K^dt(t))   (beta_joint),
evaluated at the 123 sampling dates.  The fluctuation is eps^dt(t) = c^dt(t) - ln K^dt(t).
  independent: phases psi^rRNA, psi^rDNA drawn independently and uniformly on [-pi, pi) for each replicate series, and
               eps^rRNA, eps^rDNA independent;
  correlated:  fitted phases, and eps^rRNA, eps^rDNA joined by a Gaussian copula whose correlation is calibrated so that
               corr(eps^rRNA, eps^rDNA) equals r_hat, the correlation of the residuals of the two separate fits.
Nothing is fitted to phi.  Per ASV: observed / predicted variance of phi and the Kolmogorov-Smirnov distance between the
observed phi and each prediction (nominal P, anticonservative because the 123 values are autocorrelated).
Output: data/revision_phi_distribution_oscillating.json.   Usage: python r4l_phi_distribution_oscillating.py
(r4j_phi_distribution.py is the earlier constant-mean version, SI Eqs. S30-S32.)
"""

import os, sys, pickle, json, numpy
from scipy import stats, optimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_parameter_utils, config

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
N_REP = 2000
rng = numpy.random.default_rng(20261221)


def log_gamma_unit_mean(beta, u):
    """ln of a Gamma(shape beta, mean 1) variable at uniform quantiles u."""
    return numpy.log(stats.gamma.ppf(u, beta, scale=1.0 / beta))


normal_draws = rng.standard_normal((2, 200000))


def corr_of_logs(bR, bD, rho):
    """Correlation of the log gamma variables produced by a Gaussian copula with correlation rho (used to calibrate rho
    to the observed correlation)."""
    z2 = rho * normal_draws[0] + numpy.sqrt(1 - rho**2) * normal_draws[1]
    return numpy.corrcoef(log_gamma_unit_mean(bR, stats.norm.cdf(z2)), log_gamma_unit_mean(bD, stats.norm.cdf(normal_draws[0])))[
        0, 1
    ]


def simulate(k, n_rep=N_REP):
    """Observed phi and the independent / correlated predictions (n_rep x n arrays) for ASV index k."""
    t = numpy.asarray(fits['data']['days']['DNA'][k], float)
    y = {dt: numpy.asarray(fits['data']['clr_afd'][dt][k], float) for dt in ['DNA', 'RNA']}
    par = {
        dt: dict(
            m=numpy.log(fits['param_mean_mle'][dt][k]),
            A=fits['amp_mle'][dt][k],
            w=fits['freq_mle'][dt][k],
            psi=fits['phase_mle'][dt][k],
            b=fits['beta_joint'][dt][k],
        )
        for dt in y
    }
    lnK = {dt: par[dt]['m'] + par[dt]['A'] * numpy.sin(par[dt]['w'] * t + par[dt]['psi']) for dt in y}
    eps = {dt: y[dt] - lnK[dt] for dt in y}
    r_hat = numpy.corrcoef(eps['RNA'], eps['DNA'])[0, 1]
    bR, bD = par['RNA']['b'], par['DNA']['b']
    f = lambda c: corr_of_logs(bR, bD, c) - r_hat
    rho = optimize.brentq(f, -0.999, 0.999, xtol=1e-4) if f(-0.999) < 0 < f(0.999) else numpy.sign(r_hat) * 0.999
    phi = y['RNA'] - y['DNA']
    n = len(t)

    # correlated: fitted phases, copula rho
    Z1 = rng.standard_normal((n_rep, n))
    Z2 = rho * Z1 + numpy.sqrt(1 - rho**2) * rng.standard_normal((n_rep, n))
    phi_dep = (lnK['RNA'] + log_gamma_unit_mean(bR, stats.norm.cdf(Z2))) - (
        lnK['DNA'] + log_gamma_unit_mean(bD, stats.norm.cdf(Z1))
    )
    # independent: random phases per replicate, independent fluctuations
    psiR = rng.uniform(-numpy.pi, numpy.pi, (n_rep, 1))
    psiD = rng.uniform(-numpy.pi, numpy.pi, (n_rep, 1))
    lnKR = par['RNA']['m'] + par['RNA']['A'] * numpy.sin(par['RNA']['w'] * t + psiR)
    lnKD = par['DNA']['m'] + par['DNA']['A'] * numpy.sin(par['DNA']['w'] * t + psiD)
    phi_ind = (lnKR + log_gamma_unit_mean(bR, rng.uniform(size=(n_rep, n)))) - (
        lnKD + log_gamma_unit_mean(bD, rng.uniform(size=(n_rep, n)))
    )
    return phi, phi_ind, phi_dep, r_hat, rho


if __name__ == '__main__':
    rows = []
    for k in range(len(fits['otu_labels'])):
        phi, phi_ind, phi_dep, r_hat, rho = simulate(k)
        rec = dict(
            asv=k + 1,
            r_hat=float(r_hat),
            copula_rho=float(rho),
            var_obs=float(phi.var(ddof=1)),
            var_ind=float(phi_ind.var()),
            var_dep=float(phi_dep.var()),
            mean_obs=float(phi.mean()),
            mean_ind=float(phi_ind.mean()),
            mean_dep=float(phi_dep.mean()),
        )
        for lab, s in [('ind', phi_ind.ravel()), ('dep', phi_dep.ravel())]:
            ks = stats.ks_2samp(phi, rng.choice(s, 20000, replace=False))
            rec['ks_D_' + lab] = float(ks.statistic)
            rec['ks_P_' + lab] = float(ks.pvalue)
            c = phi - phi.mean()
            sc = rng.choice(s, 20000, replace=False)
            sc = sc - s.mean()
            ks = stats.ks_2samp(c, sc)
            rec['ks_D_centered_' + lab] = float(ks.statistic)
            rec['ks_P_centered_' + lab] = float(ks.pvalue)
        rows.append(rec)

    out = os.path.join(config.data_directory, 'revision_phi_distribution_oscillating.json')
    json.dump(rows, open(out, 'w'), indent=1)
    med = lambda key: numpy.median([r[key] for r in rows])
    print(out)
    print('median r_hat %.2f, copula rho %.2f' % (med('r_hat'), med('copula_rho')))
    print(
        'predicted / observed variance, median over ASVs: independent %.2f, correlated %.2f'
        % (
            numpy.median([r['var_ind'] / r['var_obs'] for r in rows]),
            numpy.median([r['var_dep'] / r['var_obs'] for r in rows]),
        )
    )
    print(
        'KS D median: independent %.2f, correlated %.2f; centered: independent %.2f, correlated %.2f'
        % (med('ks_D_ind'), med('ks_D_dep'), med('ks_D_centered_ind'), med('ks_D_centered_dep'))
    )
    print(
        'ASVs with nominal KS P > 0.05: independent %d, correlated %d (centered: %d, %d)'
        % (
            sum(r['ks_P_ind'] > 0.05 for r in rows),
            sum(r['ks_P_dep'] > 0.05 for r in rows),
            sum(r['ks_P_centered_ind'] > 0.05 for r in rows),
            sum(r['ks_P_centered_dep'] > 0.05 for r in rows),
        )
    )
