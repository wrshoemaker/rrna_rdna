"""
SI figure: autocorrelation of rRNA:rDNA (phi = c_rRNA - c_rDNA) for every ASV (SI Fig. autocorrelation_otu_ratio), in the
layout of autocorrelation_otu_DNA/RNA (plot_autocorrelation_otu.plot_autocorrelation_otu).
Observed: utils.calculate_autocorrelation of phi (all pairs of samples at each time difference, as for rDNA and rRNA).
Predicted, independent rRNA and rDNA (SI Eq. autocorr_ratio; phases averaged as independent, white noise):
    [A_R^2/2 cos(w_R dt) + A_D^2/2 cos(w_D dt)] / [(A_R^2 + A_D^2)/2 + Psi],   Psi = psi1(b_R) + psi1(b_D)
Predicted, correlated rRNA and rDNA (SI Eq. rho_phi_dep): [D(dt) + V a^(dt/7.2 d)] / [D(0) + V], with D(dt) the
time-averaged autocovariance of the difference of the fitted sines over the sampling window, V = Psi - 2c,
c = r sqrt(psi1(b_R) psi1(b_D)), r the same-time correlation of the residuals about the fitted sines, and a the lag-1
autocorrelation of xi = resid_rRNA - resid_rDNA. Shapes are the joint MLEs (beta_joint).
Output: analysis/autocorrelation_otu_ratio.png.  Usage: python plot_autocorrelation_otu_ratio_si.py   (run from scripts/)
"""

import os, sys, pickle, numpy
from scipy.special import polygamma
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils, sine_parameter_utils

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
taxonomy_dict = utils.build_taxonomy_dict()
n_asv = len(fits['otu_labels'])
sampling_interval_days = 7.1967
color_ratio = utils.dna_rna_color_dict['ratio']


def predictions(k):
    """Observed autocorrelation of rRNA:rDNA for ASV index k and the two predictions (independent rRNA and rDNA; fitted
    phases with correlated fluctuations), at the sampled lags and on a fine lag grid."""
    t = numpy.asarray(fits['data']['days']['DNA'][k], float)
    y = {dt: numpy.asarray(fits['data']['clr_afd'][dt][k], float) for dt in ['DNA', 'RNA']}
    d = {
        dt: numpy.log(fits['param_mean_mle'][dt][k])
        + fits['amp_mle'][dt][k] * numpy.sin(fits['freq_mle'][dt][k] * t + fits['phase_mle'][dt][k])
        for dt in y
    }
    res = {dt: y[dt] - d[dt] for dt in y}
    pR, pD = float(polygamma(1, fits['beta_joint']['RNA'][k])), float(polygamma(1, fits['beta_joint']['DNA'][k]))
    r = numpy.corrcoef(res['RNA'], res['DNA'])[0, 1]
    Psi = pR + pD
    V = max(Psi - 2 * r * numpy.sqrt(pR * pD), 0)
    phi = y['RNA'] - y['DNA']
    autocorr_obs, delta_t, n_pairs = utils.calculate_autocorrelation(phi, t)
    aR, aD = fits['amp_mle']['RNA'][k], fits['amp_mle']['DNA'][k]
    wR, wD = fits['freq_mle']['RNA'][k], fits['freq_mle']['DNA'][k]
    sR, sD = fits['phase_mle']['RNA'][k], fits['phase_mle']['DNA'][k]
    xi = res['RNA'] - res['DNA']
    xi = xi - xi.mean()
    a = max(numpy.sum(xi[1:] * xi[:-1]) / numpy.sum(xi * xi), 0.0)
    dd = lambda u: aR * numpy.sin(wR * u + sR) - aD * numpy.sin(wD * u + sD)  # difference of the fitted sines
    grid = numpy.linspace(t.min(), t.max(), 4000)
    m = dd(grid).mean()

    def pred(x):
        """Predicted autocorrelation at lags x (days): returns (independent prediction, correlated prediction)."""
        x = numpy.atleast_1d(x)
        ind = (aR**2 / 2 * numpy.cos(wR * x) + aD**2 / 2 * numpy.cos(wD * x)) / ((aR**2 + aD**2) / 2 + Psi)
        # autocovariance of the fitted difference over the sampling window, plus the correlated-noise term
        D = numpy.array(
            [numpy.mean((dd(grid[grid <= t.max() - xx] + xx) - m) * (dd(grid[grid <= t.max() - xx]) - m)) for xx in x]
        )
        cor = (D + V * a ** (x / sampling_interval_days)) / (numpy.mean((dd(grid) - m) ** 2) + V)
        return ind, cor

    pred_ind, pred_cor = pred(delta_t)
    delta_t_fine = numpy.linspace(delta_t.min(), delta_t.max(), 400)
    pred_ind_fine, pred_cor_fine = pred(delta_t_fine)
    return delta_t, autocorr_obs, pred_ind, pred_cor, delta_t_fine, pred_ind_fine, pred_cor_fine


fig = plt.figure(figsize=(20, 20))
fig.subplots_adjust(bottom=0.15)
idx_all = list(range(n_asv))
chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]
better = 0

asv_count = 0
for chunk_idx, chunk in enumerate(chunk_all):
    for c_idx, c in enumerate(chunk):
        ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))
        delta_t_c, autocorr_obs_c, pred_ind_c, pred_cor_c, dt_fine, pred_ind_fine, pred_cor_fine = predictions(
            asv_count
        )
        better += numpy.sqrt(numpy.mean((autocorr_obs_c - pred_cor_c) ** 2)) < numpy.sqrt(
            numpy.mean((autocorr_obs_c - pred_ind_c) ** 2)
        )

        ax.scatter(delta_t_c, autocorr_obs_c, s=7, alpha=1, zorder=1, c=color_ratio, label='Observed')
        ax.plot(dt_fine, pred_ind_fine, ls='-', lw=2.5, zorder=2, c='0.6', label='Predicted, independent rRNA and rDNA')
        ax.plot(
            dt_fine, pred_cor_fine, ls='-', lw=3, zorder=3, c=color_ratio, label='Predicted, correlated rRNA and rDNA'
        )

        ax.set_xlabel("Time difference (days), " + r'$\Delta t$', fontsize=10)
        ax.set_ylabel("Autocorrelation, " + utils.sample_label_dict['ratio'], fontsize=10)
        ax.set_title('ASV %d (%s)' % (asv_count + 1, taxonomy_dict[fits['otu_labels'][asv_count]]['family']), fontsize=12)

        if (chunk_idx == 0) and (c_idx == 0):
            ax.legend(loc='upper right', fontsize=8)

        asv_count += 1

print(
    'correlated prediction closer to the observed autocorrelation (RMS over all time differences) for %d of %d ASVs'
    % (better, n_asv)
)

fig.subplots_adjust(hspace=0.35, wspace=0.40)
fig_name = "%sautocorrelation_otu_ratio.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
