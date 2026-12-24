"""
Revision analysis 4d (Reviewer A-E5): are rRNA and rDNA fluctuations independent, and does it matter for phi = clr_R - clr_D?
Per ASV: residuals about the fitted sines (log scale, Eq. S13); their same-day correlation; and Var(phi) predicted
  independent:  Var_t[d_R - d_D] + psi1(beta_R) + psi1(beta_D)
  correlated:   the same minus 2 Cov(res_R, res_D)
with d = A sin(omega t + psi) evaluated at the sample dates and beta = beta_joint (joint MLE; falls back to beta_corrected,
for which psi1(beta_corrected) = residual variance, in pickles made before 2026-10-26).
Also the lag-1 autocorrelation of phi: observed vs predicted from the deterministic part plus the residual covariance.
"""

import os, sys, pickle, json, numpy
from scipy import stats
from scipy.special import polygamma

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sine_parameter_utils, config

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))


def det(dt, k, t):
    """Fitted log-mean (oscillation) of data type dt for ASV index k at days t."""
    f, a, ph, m = [fits[p + '_mle'][dt][k] for p in ['freq', 'amp', 'phase', 'param_mean']]
    return numpy.log(m) + a * numpy.sin(f * t + ph)


def ac1(z):
    """Lag-1 autocorrelation of z."""
    z = z - z.mean()
    return numpy.sum(z[1:] * z[:-1]) / numpy.sum(z * z)


rows = []
for k in range(len(fits['otu_labels'])):
    tD = numpy.array(fits['data']['days']['DNA'][k])
    tR = numpy.array(fits['data']['days']['RNA'][k])
    assert numpy.array_equal(tD, tR)
    yD = numpy.array(fits['data']['clr_afd']['DNA'][k])
    yR = numpy.array(fits['data']['clr_afd']['RNA'][k])
    dD, dR = det('DNA', k, tD), det('RNA', k, tR)
    rD, rR = yD - dD, yR - dR
    phi = yR - yD
    ddet = dR - dD
    r = stats.pearsonr(rR, rD)[0]
    cov = numpy.cov(rR, rD)[0, 1]
    bkey = 'beta_joint' if 'beta_joint' in fits else 'beta_corrected'
    psiR, psiD = [float(polygamma(1, fits[bkey][d][k])) for d in ['RNA', 'DNA']]
    v_ind = numpy.var(ddet) + psiR + psiD
    v_cor = v_ind - 2 * cov
    v_obs = numpy.var(phi, ddof=1)

    # lag-1 autocorrelation of phi: deterministic lag-1 autocovariance + residual-difference lag-1 autocovariance
    def acov1(z):
        z = z - z.mean()
        return numpy.mean(z[1:] * z[:-1])

    ac_ind = (acov1(ddet) + acov1(rR) + acov1(rD)) / v_ind
    ac_cor = (acov1(ddet) + acov1(rR - rD)) / v_cor
    rows.append(
        dict(
            asv=k + 1,
            r_resid=r,
            var_obs=v_obs,
            var_ind=v_ind,
            var_cor=v_cor,
            ac1_obs=ac1(phi),
            ac1_ind=ac_ind,
            ac1_cor=ac_cor,
            var_R=numpy.var(yR, ddof=1),
            var_D=numpy.var(yD, ddof=1),
        )
    )
    print(
        'ASV%-3d r(res_R,res_D) %+.2f   Var(phi) obs %.2f  indep %.2f  corr %.2f   | Var(R) %.2f Var(D) %.2f   ac1(phi) obs %.2f indep %.2f corr %.2f'
        % (k + 1, r, v_obs, v_ind, v_cor, rows[-1]['var_R'], rows[-1]['var_D'], rows[-1]['ac1_obs'], ac_ind, ac_cor)
    )
by_column = {k: numpy.array([r[k] for r in rows]) for k in rows[0]}
print(
    '\nresidual correlation: median %.2f, range %.2f to %.2f, %d/21 > 0, %d/21 P<0.05'
    % (
        numpy.median(by_column['r_resid']),
        by_column['r_resid'].min(),
        by_column['r_resid'].max(),
        (by_column['r_resid'] > 0).sum(),
        sum(
            stats.pearsonr(
                numpy.array(fits['data']['clr_afd']['RNA'][k]) - det('RNA', k, numpy.array(fits['data']['days']['RNA'][k])),
                numpy.array(fits['data']['clr_afd']['DNA'][k]) - det('DNA', k, numpy.array(fits['data']['days']['DNA'][k])),
            )[1]
            < 0.05
            for k in range(21)
        ),
    )
)
for lab in ['var_ind', 'var_cor']:
    lr = numpy.log(by_column[lab] / by_column['var_obs'])
    print(
        '%s / observed Var(phi): median ratio %.2f (range %.2f-%.2f); RMS log error %.2f'
        % (lab, numpy.exp(numpy.median(lr)), numpy.exp(lr.min()), numpy.exp(lr.max()), numpy.sqrt(numpy.mean(lr**2)))
    )
for lab in ['ac1_ind', 'ac1_cor']:
    print(
        '%s vs observed lag-1 autocorrelation of phi: median abs error %.2f, r = %.2f'
        % (lab, numpy.median(numpy.abs(by_column[lab] - by_column['ac1_obs'])), stats.pearsonr(by_column[lab], by_column['ac1_obs'])[0])
    )
print(
    'Var(phi) < Var(rDNA) for %d/21 ASVs; < Var(rRNA) for %d/21'
    % ((by_column['var_obs'] < by_column['var_D']).sum(), (by_column['var_obs'] < by_column['var_R']).sum())
)
json.dump(rows, open(os.path.join(config.data_directory, 'revision_independence.json'), 'w'), indent=1)
