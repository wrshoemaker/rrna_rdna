"""
SI figure: cross-spectral rRNA-rDNA lag with 10^4 multivariate phase-randomized surrogates.
a-c) global mean lag (days; positive = rRNA leads) against its null, for Welch segments of 123, 64 and 32 samples;
d) per-ASV lags in days for each segment length, with their two-sided Monte Carlo P-values (none < 0.05).
Input: data/revision_cpsd_redo.json (r2b_cpsd_redo.py). Output: analysis/cpsd_lag.png/.pdf (SI Fig. cpsd_lag_hist)
"""

import os, sys, json, numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

color_rna, color_dna = '#FF6347', '#87CEEB'
cpsd = json.load(open(os.path.join(config.data_directory, 'revision_cpsd_redo.json')))
segment_lengths = ['123', '64', '32']

fig = plt.figure(figsize=(13, 8))
for j, w in enumerate(segment_lengths):
    ax = plt.subplot2grid((2, 3), (0, j))
    null = numpy.array(cpsd[w]['global_null'])
    null = null[numpy.isfinite(null)]
    lim = max(abs(numpy.percentile(null, [0.1, 99.9])).max(), abs(cpsd[w]['global_obs'])) * 1.1
    ax.axvspan(0, lim, color=color_rna, alpha=0.18, lw=0)
    ax.axvspan(-lim, 0, color=color_dna, alpha=0.25, lw=0)
    ax.hist(null, bins=numpy.linspace(-lim, lim, 41), histtype='step', color='k', lw=2, density=True, label='Null')
    ax.axvline(cpsd[w]['global_obs'], color='k', ls='--', lw=2, label='Observed')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom for the legend and P
    ax.set_xlabel('Global mean lag (days)', fontsize=11)
    if j == 0:
        ax.set_ylabel('Probability density', fontsize=11)
    ax.set_title('%s samples%s' % (w, ' (full series)' if w == '123' else ''), fontsize=12)
    ax.text(0.97, 0.95, r'$P = %.2f$' % cpsd[w]['p_global'], transform=ax.transAxes, ha='right', va='top', fontsize=12)
    if j == 0:
        ax.legend(loc='upper left', fontsize=7, frameon=False)
    ax.text(
        -0.1,
        1.07,
        utils.sub_plot_labels[j],
        fontsize=10,
        fontweight='bold',
        ha='center',
        va='center',
        transform=ax.transAxes,
    )

ax = plt.subplot2grid((2, 3), (1, 0), colspan=3)
n_asv = len(cpsd['123']['obs'])
x = numpy.arange(1, n_asv + 1)
lim = 1.4 * max(max(abs(v) for v in cpsd[w]['obs'] if numpy.isfinite(v)) for w in segment_lengths)
ax.axhspan(0, lim, color=color_rna, alpha=0.18, lw=0)
ax.axhspan(-lim, 0, color=color_dna, alpha=0.25, lw=0)

for w, off, mk in [('123', -0.22, 'o'), ('64', 0, 's'), ('32', 0.22, '^')]:
    ax.scatter(
        x + off,
        cpsd[w]['obs'],
        marker=mk,
        s=45,
        facecolor='white' if w != '123' else 'k',
        edgecolor='k',
        lw=1.2,
        zorder=3,
        label='%s samples' % w,
    )

ax.axhline(0, color='k', lw=1)
ax.set_xticks(x)
ax.set_xlim(0.4, n_asv + 0.6)
ax.set_ylim(-lim, lim)
ax.set_xlabel('ASV', fontsize=11)
ax.set_ylabel('Cross-spectral lag (days)', fontsize=11)
ax.text(0.995, 0.96, 'rRNA precedes rDNA', transform=ax.transAxes, ha='right', va='top', fontsize=12)
ax.text(0.995, 0.04, 'rDNA precedes rRNA', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
ax.legend(title='Segment length', loc='upper left', fontsize=10, title_fontsize=10, frameon=False, ncol=3)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[3],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)

fig.subplots_adjust(hspace=0.35, wspace=0.4)
fig_name = "%scpsd_lag.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()

print(fig_name)
print(
    {
        w: (
            round(min(cpsd[w]['obs']), 2),
            round(max(cpsd[w]['obs']), 2),
            round(min(cpsd[w]['p_asv']), 3),
            round(cpsd[w]['global_obs'], 2),
            round(float(numpy.nanstd(cpsd[w]['global_null'])), 2),
        )
        for w in segment_lengths
    }
)
