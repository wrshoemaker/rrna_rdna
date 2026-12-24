"""
Revision analysis 4j (Reviewer A-E5, SI Eqs. S30-S32): does the predicted distribution of phi = ln(rRNA/rDNA) explain the data?
Per ASV, the observed values phi_i(t) over the 123 dates are compared with two predictions built only from the rRNA and
rDNA series separately, as in the SI (constant-mean gamma fits to x = exp(CLR): shape beta by MLE, mean = sample mean):
  independent (SI Eq. S32): X ~ Gamma(beta_D, mean xbar_D), Y ~ Gamma(beta_R, mean xbar_R) independent; phi = ln(Y/X),
      a log-beta-prime distribution (closed form; sampled here).
  dependent: same gamma margins, joined by a Gaussian copula whose correlation is calibrated so that corr(ln X, ln Y)
      equals the observed correlation of the rRNA and rDNA CLR series over time.
Reported: observed / predicted variance, and the Kolmogorov-Smirnov distance D (with the nominal P, which is
anticonservative because the 123 values are autocorrelated), for phi itself and for phi centered on its mean.
Usage: python r4j_phi_distribution.py
"""

import os, sys, pickle, json, numpy
from scipy import stats, optimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_parameter_utils, config
import sine_mle_fast as F

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
n_draws = 200000
rng = numpy.random.default_rng(20261028)
normal_draws = rng.standard_normal((2, n_draws))


def draw(bD, mD, bR, mR, rho):
    """Draws of ln(Y/X), ln X and ln Y for gamma margins (shapes bD, bR; means mD, mR) joined by a Gaussian copula with
    correlation rho."""
    z1 = normal_draws[0]
    z2 = rho * normal_draws[0] + numpy.sqrt(1 - rho**2) * normal_draws[1]
    X = stats.gamma.ppf(stats.norm.cdf(z1), bD, scale=mD / bD)
    Y = stats.gamma.ppf(stats.norm.cdf(z2), bR, scale=mR / bR)
    return numpy.log(Y) - numpy.log(X), numpy.log(X), numpy.log(Y)


rows = []
for k in range(len(fits['otu_labels'])):
    yD = numpy.array(fits['data']['clr_afd']['DNA'][k], float)
    yR = numpy.array(fits['data']['clr_afd']['RNA'][k], float)
    xD, xR = numpy.exp(yD), numpy.exp(yR)
    phi = yR - yD
    bD, _ = F.mle_beta(xD)
    bR, _ = F.mle_beta(xR)
    mD, mR = xD.mean(), xR.mean()
    target = numpy.corrcoef(yR, yD)[0, 1]
    ind = draw(bD, mD, bR, mR, 0.0)[0]
    f = lambda c: numpy.corrcoef(*draw(bD, mD, bR, mR, c)[1:])[0, 1] - target
    c = optimize.brentq(f, -0.999, 0.999, xtol=1e-3) if f(-0.999) < 0 < f(0.999) else numpy.sign(target) * 0.999
    dep = draw(bD, mD, bR, mR, c)[0]
    rec = dict(
        asv=k + 1,
        beta_D=bD,
        beta_R=bR,
        corr_logs=target,
        copula_rho=c,
        var_obs=float(phi.var(ddof=1)),
        var_ind=float(ind.var()),
        var_dep=float(dep.var()),
        mean_obs=float(phi.mean()),
        mean_ind=float(ind.mean()),
        mean_dep=float(dep.mean()),
        skew_obs=float(stats.skew(phi)),
        skew_ind=float(stats.skew(ind)),
        skew_dep=float(stats.skew(dep)),
    )
    for lab, s in [('ind', ind), ('dep', dep)]:
        ks = stats.ks_2samp(phi, s)
        kc = stats.ks_2samp(phi - phi.mean(), s - s.mean())
        rec['KS_' + lab], rec['KSp_' + lab], rec['KSc_' + lab], rec['KScp_' + lab] = (
            ks.statistic,
            ks.pvalue,
            kc.statistic,
            kc.pvalue,
        )
    rows.append(rec)
    print(
        'ASV%-3d corr %.2f | Var obs %.2f ind %.2f dep %.2f | mean obs %+.2f ind %+.2f dep %+.2f | skew obs %+.2f ind %+.2f dep %+.2f | KS ind %.2f (P %.1g) dep %.2f (P %.1g)'
        % (
            k + 1,
            target,
            rec['var_obs'],
            rec['var_ind'],
            rec['var_dep'],
            rec['mean_obs'],
            rec['mean_ind'],
            rec['mean_dep'],
            rec['skew_obs'],
            rec['skew_ind'],
            rec['skew_dep'],
            rec['KS_ind'],
            rec['KSp_ind'],
            rec['KS_dep'],
            rec['KSp_dep'],
        )
    )
by_column = {key: numpy.array([r[key] for r in rows]) for key in rows[0]}
print(
    '\ncorrelation of rRNA and rDNA CLR series: median %.2f (%.2f-%.2f)'
    % (numpy.median(by_column['corr_logs']), by_column['corr_logs'].min(), by_column['corr_logs'].max())
)
for lab in ['ind', 'dep']:
    rat = by_column['var_' + lab] / by_column['var_obs']
    print(
        '%s: predicted/observed variance median %.2f (%.2f-%.2f); mean error median %.2f; KS D median %.2f, nominal P<0.05 for %d/21; centered KS D median %.2f, P<0.05 for %d/21'
        % (
            lab,
            numpy.median(rat),
            rat.min(),
            rat.max(),
            numpy.median(numpy.abs(by_column['mean_' + lab] - by_column['mean_obs'])),
            numpy.median(by_column['KS_' + lab]),
            (by_column['KSp_' + lab] < 0.05).sum(),
            numpy.median(by_column['KSc_' + lab]),
            (by_column['KScp_' + lab] < 0.05).sum(),
        )
    )
print(
    'skew: observed median %+.2f, independent %+.2f, dependent %+.2f'
    % (numpy.median(by_column['skew_obs']), numpy.median(by_column['skew_ind']), numpy.median(by_column['skew_dep']))
)
json.dump(rows, open(os.path.join(config.data_directory, 'revision_phi_distribution.json'), 'w'), indent=1)
