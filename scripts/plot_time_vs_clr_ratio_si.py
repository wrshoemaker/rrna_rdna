"""
SI figure: rRNA:rDNA (phi = c_rRNA - c_rDNA) over time for every ASV (SI Fig. time_vs_clr_ratio), in the layout of
time_vs_abundance_clr_DNA/RNA (sine_parameter_utils.plot_time_vs_abundance_clr).
Observed phi and the mean trajectory predicted by the correlated model of Fig. 3 (fitted phases; the mean does not depend on r) [ln xbar_R(t) + psi0(b_R) - ln b_R] - [ln xbar_D(t) + psi0(b_D) - ln b_D].
The coverage of the 95% prediction limits +-1.96 sqrt(Psi) (independent rRNA and rDNA) and +-1.96 sqrt(Psi - 2c)
(correlated), Psi = psi1(b_R) + psi1(b_D), c = r sqrt(psi1(b_R) psi1(b_D)), is printed but not drawn. Shapes are the joint MLEs (beta_joint); r is the same-time correlation of the residuals
about the fitted sines.
Output: analysis/time_vs_clr_ratio.png.  Usage: python plot_time_vs_clr_ratio_si.py   (run from scripts/)
"""

import os, sys, pickle, numpy
from scipy.special import polygamma, digamma
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils, sine_parameter_utils

fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
taxonomy_dict = sine_parameter_utils.taxonomy_dict
minor_days, major_days, major_labels = (
    sine_parameter_utils.minor_days,
    sine_parameter_utils.major_days,
    sine_parameter_utils.major_labels,
)
n_asv = len(fits['otu_labels'])
color_ratio = utils.dna_rna_color_dict['ratio']


def log_mean(k, dt, t):
    """Expected ln abundance of the fitted gamma with oscillating mean: ln xbar(t) + psi0(b) - ln b."""
    b = fits['beta_joint'][dt][k]
    return (
        numpy.log(fits['param_mean_mle'][dt][k])
        + fits['amp_mle'][dt][k] * numpy.sin(fits['freq_mle'][dt][k] * t + fits['phase_mle'][dt][k])
        + digamma(b)
        - numpy.log(b)
    )


def series(k):
    """rRNA:rDNA over time for ASV index k with the quantities for its prediction bands: returns (days, phi, trigamma
    of the rRNA shape, trigamma of the rDNA shape, correlation of the fluctuations)."""
    t = numpy.asarray(fits['data']['days']['DNA'][k], float)
    y = {dt: numpy.asarray(fits['data']['clr_afd'][dt][k], float) for dt in ['DNA', 'RNA']}
    res = {dt: y[dt] - log_mean(k, dt, t) for dt in y}
    pR, pD = float(polygamma(1, fits['beta_joint']['RNA'][k])), float(polygamma(1, fits['beta_joint']['DNA'][k]))
    r = numpy.corrcoef(res['RNA'], res['DNA'])[0, 1]
    return t, y['RNA'] - y['DNA'], pR, pD, r


fig = plt.figure(figsize=(20, 20))
fig.subplots_adjust(bottom=0.15)
idx_all = list(range(n_asv))
chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]
cov_i, cov_d = [], []

for chunk_idx, chunk in enumerate(chunk_all):
    for c_idx, k in enumerate(chunk):
        ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))
        t, phi, pR, pD, r = series(k)
        Psi = pR + pD
        V = max(Psi - 2 * r * numpy.sqrt(pR * pD), 0)
        si, sd = 1.96 * numpy.sqrt(Psi), 1.96 * numpy.sqrt(V)
        mean_obs = log_mean(k, 'RNA', t) - log_mean(k, 'DNA', t)
        cov_i.append(numpy.mean(numpy.abs(phi - mean_obs) <= si))
        cov_d.append(numpy.mean(numpy.abs(phi - mean_obs) <= sd))

        days_range = numpy.linspace(min(t), max(t), 1000)
        mean = log_mean(k, 'RNA', days_range) - log_mean(k, 'DNA', days_range)
        ax.plot(days_range, mean, ls='-', lw=3, c=color_ratio, zorder=3, label='Predicted, correlated (mean)')
        ax.scatter(t, phi, s=8, alpha=1, c=color_ratio, zorder=4, label='Observed')

        ax.set_xlabel("Time (days)", fontsize=10)
        ax.set_ylabel("rRNA:rDNA, " + r'$\phi_{i}(t)$', fontsize=10)
        ax.set_title('ASV %d (%s)' % (k + 1, taxonomy_dict[fits['otu_labels'][k]]['family']), fontsize=11)
        ax.set_xlim([0, max(t)])
        ax.set_xticks(minor_days, minor=True)
        ax.set_xticks(major_days, minor=False)
        ax.set_xticklabels(major_labels, minor=False, fontsize=7)
        lo, hi = min(phi.min(), mean.min()), max(phi.max(), mean.max())
        pad = 0.08 * (hi - lo)
        ax.set_ylim([lo - pad, hi + pad])

        if (chunk_idx == 0) and (c_idx == 0):
            ax.legend(loc='best', fontsize=6)

print(
    '95%% prediction coverage of observed phi: independent median %.2f, correlated median %.2f (range %.2f-%.2f)'
    % (numpy.median(cov_i), numpy.median(cov_d), min(cov_d), max(cov_d))
)

fig.subplots_adjust(hspace=0.35, wspace=0.40)
fig_name = "%stime_vs_clr_ratio.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
