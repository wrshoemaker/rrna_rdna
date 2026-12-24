"""
SI figure: correlation time of the fluctuations about the fitted oscillations.
(The autocorrelation of the residuals, formerly panel a, is main Fig. 3d, drawn by plot_fig3_revised.py.)
a) Ornstein-Uhlenbeck correlation time (maximum likelihood at the sampling dates; 95% profile interval) per ASV for rDNA,
   rRNA and xi;
b) rRNA vs rDNA correlation time per ASV.
Inputs: data/param_otu_mle_dict.pickle, data/revision_ou_residuals.json (revision/r8_ou_residuals.py)
Output: analysis/ou_residuals.png/.pdf.  Usage: python plot_ou_residuals_si.py   (run from scripts/)
"""

import os, sys, json, pickle, numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils, sine_parameter_utils

color_dna, color_rna, color_xi = '#87CEEB', '#FF6347', 'k'
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
ou_fits = {
    (d['asv'], d['dtype']): d
    for d in json.load(open(os.path.join(config.data_directory, 'revision_ou_residuals.json')))
}
n_asv = len(fits['otu_labels'])
n_lags = 13


def resid(k, dt):
    """Residuals of CLR abundance about the fitted oscillation for ASV index k and data type dt, sorted by day; returns
    (days, residuals)."""
    t = numpy.asarray(fits['data']['days'][dt][k], float)
    y = numpy.asarray(fits['data']['clr_afd'][dt][k], float)
    r = (
        y
        - numpy.log(fits['param_mean_mle'][dt][k])
        - fits['amp_mle'][dt][k] * numpy.sin(fits['freq_mle'][dt][k] * t + fits['phase_mle'][dt][k])
    )
    o = numpy.argsort(t)
    return t[o], r[o]


def acf(x):
    """Sample autocorrelation of x at lags 0 to n_lags - 1 (in samples)."""
    x = x - x.mean()
    return numpy.array([1.0] + [numpy.sum(x[L:] * x[:-L]) / numpy.sum(x * x) for L in range(1, n_lags)])


acfD, acfR, xis = [], [], []
for k in range(n_asv):
    t, rD = resid(k, 'DNA')
    _, rR = resid(k, 'RNA')
    acfD.append(acf(rD))
    acfR.append(acf(rR))
    xis.append(acf(rR - rD))
sampling_interval_days = numpy.median(numpy.diff(t))
lags = numpy.arange(n_lags) * sampling_interval_days
median_tau = {dt: numpy.median([ou_fits[(k + 1, dt)]['theta_d'] for k in range(n_asv)]) for dt in ['DNA', 'RNA', 'XI']}
th_s = numpy.median([ou_fits[(k + 1, dt)]['theta_d'] for k in range(n_asv) for dt in ['DNA', 'RNA']])

fig = plt.figure(figsize=(10.5, 4.2))
ax = plt.subplot2grid((1, 6), (0, 0), colspan=4)
x = numpy.arange(1, n_asv + 1)

for dt, col, off, mk, lab in [
    ('DNA', color_dna, -0.22, 'o', 'rDNA'),
    ('RNA', color_rna, 0, 'o', 'rRNA'),
    ('XI', color_xi, 0.22, 'D', r'rRNA:rDNA, $\xi_i$'),
]:
    v = numpy.array([ou_fits[(k, dt)]['theta_d'] for k in x])
    lo = numpy.array([ou_fits[(k, dt)]['theta_lo'] for k in x])
    hi = numpy.array([ou_fits[(k, dt)]['theta_hi'] for k in x])
    ax.errorbar(
        x + off,
        v,
        yerr=[v - lo, hi - v],
        fmt=mk,
        ms=5.5,
        color=col,
        mec='k' if dt != 'XI' else 'k',
        mew=0.6,
        mfc=col if dt != 'XI' else 'white',
        elinewidth=1.2,
        capsize=0,
        label=lab,
    )

ax.axhline(th_s, color='k', ls=':', lw=1.2)
ax.set_yscale('log')
ax.set_yticks([1, 2, 5, 10, 20, 50])
ax.set_yticklabels(['1', '2', '5', '10', '20', '50'])
ax.set_xticks(x)
ax.set_xlim(0.4, n_asv + 0.6)
ax.set_xlabel('ASV', fontsize=11)
ax.set_ylabel(r'Correlation time, $\tau^{c}$ (days)', fontsize=11)
ax.legend(loc='upper left', fontsize=9, frameon=False, ncol=3)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[0],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)

ax = plt.subplot2grid((1, 6), (0, 4), colspan=2)
tau_dna = numpy.array([ou_fits[(k, 'DNA')]['theta_d'] for k in x])
tau_rna = numpy.array([ou_fits[(k, 'RNA')]['theta_d'] for k in x])
lim = [5, 35]

ax.plot(lim, lim, color='0.5', ls='--', lw=1)
ax.scatter(tau_dna, tau_rna, s=45, color='k', zorder=3)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(lim)
ax.set_ylim(lim)

for a in (ax.xaxis, ax.yaxis):
    a.set_major_locator(matplotlib.ticker.FixedLocator([5, 10, 20, 30]))
    a.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%d'))
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())

r = numpy.corrcoef(numpy.log(tau_dna), numpy.log(tau_rna))[0, 1]
ax.text(0.05, 0.95, r'$r = %.2f$' % numpy.corrcoef(tau_dna, tau_rna)[0, 1], transform=ax.transAxes, va='top', fontsize=11)
ax.set_xlabel(r'rDNA $\tau^{c}$ (days)', fontsize=11)
ax.set_ylabel(r'rRNA $\tau^{c}$ (days)', fontsize=11)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[1],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)

fig.subplots_adjust(hspace=0.35, wspace=1.4)
fig_name = "%sou_residuals.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()

print(fig_name)
print(
    'DT %.2f, median tau DNA %.1f RNA %.1f all %.1f, xi %.1f, r %.2f'
    % (sampling_interval_days, median_tau['DNA'], median_tau['RNA'], th_s, median_tau['XI'], numpy.corrcoef(tau_dna, tau_rna)[0, 1])
)
