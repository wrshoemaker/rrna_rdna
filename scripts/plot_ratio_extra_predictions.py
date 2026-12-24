"""
Two further tests of the rRNA:rDNA predictions of Fig. 3 (data/revision_ratio_extra_predictions.json, from
revision/r4m_ratio_extra_predictions.py), drawn at print size like plot_fig3_revised.py.
  ratio_seasonal_amplitude.png  fitted seasonal amplitude of rRNA:rDNA per ASV: observed vs predicted (median and 95% of
                                the amplitude fitted to series simulated under each prediction)
  ratio_out_of_sample.png       predictions from fits to the first 60% of the dates, tested on the last 40%:
                                a) distribution of rRNA:rDNA (pooled over ASVs), b) autocorrelation (median over ASVs)
Usage: python plot_ratio_extra_predictions.py   (run from scripts/)
"""

import os, sys, json, numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

results = json.load(open(os.path.join(config.data_directory, 'revision_ratio_extra_predictions.json')))
analysis_dir = config.analysis_directory
TICK, LAB, LEG, DPI = 6, 7, 5.5, 600


def style(ax):
    """Apply the shared print-size tick and spine widths to an axes."""
    ax.tick_params(labelsize=TICK, length=2.5, width=0.6, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


# 1) seasonal amplitude
amplitude = results['amplitude']
obs = numpy.array([r['obs'] for r in amplitude])
fig, ax = plt.subplots(figsize=(2.3, 2.05))
fig.subplots_adjust(left=0.22, right=0.96, bottom=0.2, top=0.9)
style(ax)
for key, col, mk, off in [('ind', '0.6', 's', 1.0), ('dep', 'k', 'o', 1.0)]:
    med = numpy.array([r[key + '_median'] for r in amplitude])
    lo = numpy.array([r[key + '_lo'] for r in amplitude])
    hi = numpy.array([r[key + '_hi'] for r in amplitude])
    ax.vlines(obs, lo, hi, color=col, lw=0.6, zorder=2)
    ax.scatter(obs, med, s=10, marker=mk, color=col, zorder=3)
lim = [0.07, 12]
ax.plot(lim, lim, color='k', ls='--', lw=0.6, zorder=1)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(0.08, 1)
ax.set_ylim(lim)
ax.set_xlabel(r'Observed amplitude of rRNA:rDNA, $A_{\phi}$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel(r'Predicted amplitude, $A_{\phi}$', fontsize=LAB, labelpad=1.5)
ax.set_title('Seasonal cycle of rRNA:rDNA', fontsize=LAB, pad=2)
ax.legend(
    handles=[
        Line2D([], [], marker='s', ls='', color='0.6', ms=3, label='Predicted, independent'),
        Line2D([], [], marker='o', ls='', color='k', ms=3, label='Predicted, correlated'),
        Line2D([], [], color='k', ls='--', lw=0.6, label='1:1'),
    ],
    loc='upper left',
    fontsize=LEG,
    frameon=False,
    handletextpad=0.2,
)
fig.savefig(analysis_dir + 'ratio_seasonal_amplitude.png', format='png', dpi=DPI)
plt.close(fig)
inside = lambda k: sum(r[k + '_lo'] <= r['obs'] <= r[k + '_hi'] for r in amplitude)
print(
    'amplitude: observed inside the 95%% range for %d (correlated), %d (independent) of %d ASVs'
    % (inside('dep'), inside('ind'), len(amplitude))
)

# 2) out of sample
out_of_sample = results['out_of_sample']
bins = numpy.linspace(-8, 8, 81)
centers = (bins[1:] + bins[:-1]) / 2
h_ind = numpy.mean([numpy.histogram(r['z_ind'], bins, density=True)[0] for r in out_of_sample], 0)
h_dep = numpy.mean([numpy.histogram(r['z_dep'], bins, density=True)[0] for r in out_of_sample], 0)
z_obs = numpy.concatenate([r['z_obs'] for r in out_of_sample])
hist_density, e = numpy.histogram(z_obs, 20, density=True)
bin_centers = (e[1:] + e[:-1]) / 2
fig = plt.figure(figsize=(4.6, 2.05))
ax = plt.subplot2grid((1, 2), (0, 0))
style(ax)
ax.scatter(bin_centers[hist_density > 0], hist_density[hist_density > 0], s=12, facecolors='none', edgecolors='k', linewidths=0.8, zorder=3, label='Observed')
ax.plot(centers, numpy.where(h_ind > 0, h_ind, numpy.nan), color='k', ls=':', lw=1.6, label='Predicted, independent')
ax.plot(centers, numpy.where(h_dep > 0, h_dep, numpy.nan), color='k', ls='-', lw=1.2, label='Predicted, correlated')
ax.set_yscale('log')
ax.set_ylim(hist_density[hist_density > 0].min() / 3, hist_density.max() * 30)
ax.set_xlim(-6.5, 6.5)
ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
ax.set_xlabel(r'Rescaled rRNA:rDNA within ASV, $\phi$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel('Probability density', fontsize=LAB, labelpad=1.5)
ax.set_title('Pooled over ASVs', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handletextpad=0.3, borderaxespad=0.3)
ax.text(
    -0.25,
    1.08,
    utils.sub_plot_labels[0],
    fontsize=9,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)
ax = plt.subplot2grid((1, 2), (0, 1))
style(ax)
lag_days = numpy.array(out_of_sample[0]['lag_days'])
ax.axhline(0, color='k', lw=0.5, zorder=0)
ax.scatter(lag_days, numpy.median([r['acf_obs'] for r in out_of_sample], 0), s=5, c='k', zorder=3)
ax.plot(lag_days, numpy.median([r['acf_ind'] for r in out_of_sample], 0), color='k', ls=':', lw=1.6)
ax.plot(lag_days, numpy.median([r['acf_dep'] for r in out_of_sample], 0), color='k', ls='-', lw=1.2)
ax.set_xlim(-5, lag_days[-1] + 5)
ax.set_ylim(-0.6, 1.05)
ax.set_xlabel(r'Time difference (days), $\Delta t$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel('rRNA:rDNA autocorrelation', fontsize=LAB, labelpad=1.5)
ax.set_title('Median over ASVs', fontsize=LAB, pad=2)
ax.text(
    -0.25,
    1.08,
    utils.sub_plot_labels[1],
    fontsize=9,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)
fig.suptitle(
    'Fitted to the first %d%% of dates, predicted for the last %d%%'
    % (round(100 * results['train_fraction']), round(100 * (1 - results['train_fraction']))),
    fontsize=LAB,
    y=1.0,
)
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.2, top=0.84, wspace=0.42)
fig.savefig(analysis_dir + 'ratio_out_of_sample.png', format='png', dpi=DPI)
plt.close(fig)
print(
    'out of sample: median var ratio correlated %.2f, independent %.2f'
    % (numpy.median([r['var_dep'] / r['var_obs'] for r in out_of_sample]), numpy.median([r['var_ind'] / r['var_obs'] for r in out_of_sample]))
)
