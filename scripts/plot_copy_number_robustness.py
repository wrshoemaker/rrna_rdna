"""
SI figure: robustness of the operon copy number vs time-averaged rRNA:rDNA regression.
a) the regression with ASVs colored by family (OLS fit, n = 7);
b) PGLS slope (+-1.96 SE) against Pagel's lambda (data/revision_pgls_copy_number.log, full covariance; r4i_pgls_copy_number.R),
   with the maximum-likelihood lambda.
The bootstrap of genus copy numbers (10^4 resamples) is still computed and printed for the SI text; it is drawn as the
inset of main Fig. 4b (plot_fig4_revised.py), not here.
Input: data/revision_copy_number_points.tsv. Output: analysis/copy_number_robustness.png/.pdf (SI Fig. copy_number_robustness)
"""

import os, sys, numpy, csv, ast
from scipy import stats
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

rows = list(
    csv.DictReader(open(os.path.join(config.data_directory, 'revision_copy_number_points.tsv')), delimiter='\t')
)
g = numpy.array([float(r['copy_number']) for r in rows])
gsd = numpy.array([float(r['copy_sd']) for r in rows])
phi = numpy.array([float(r['phi_mean']) for r in rows])
fam = [r['family'] for r in rows]
gen = [r['genus'] for r in rows]
COL = {
    'Comamonadaceae': '#1b9e77',
    'Sporichthyaceae': '#d95f02',
    'Methylophilaceae': '#7570b3',
    'Burkholderiaceae': '#e7298a',
}

fig = plt.figure(figsize=(9.5, 4))
ax = plt.subplot2grid((1, 2), (0, 0))
fit = stats.linregress(numpy.log(g), phi)
g_grid = numpy.linspace(0.95, 2.6, 100)
ax.plot(g_grid, fit.intercept + fit.slope * numpy.log(g_grid), 'k--', lw=2, zorder=1)

for f in COL:
    m = numpy.array([x == f for x in fam])
    ax.scatter(g[m], phi[m], s=90, color=COL[f], edgecolor='k', lw=1, zorder=3, label=f)

for i, r in enumerate(rows):
    off, ha = {'9': ((8, 3), 'left'), '11': ((8, -12), 'left')}.get(r['asv'], ((7, 3), 'left'))
    if g[i] >= 2.2:
        off, ha = (-8, 3), 'right'  # largest copy numbers: label on the left so it stays in the frame
    if r['asv'] == '7':
        off, ha = (0, -16), 'center'  # centered below the point, clear of the fit line
    ax.annotate(
        'ASV %s' % r['asv'],
        (g[i], phi[i]),
        xytext=off,
        textcoords='offset points',
        fontsize=9,
        ha=ha,
        annotation_clip=True,
    )

ax.set_xscale('log')
ax.set_xticks([1, 1.5, 2, 2.5])
ax.set_xticklabels(['1', '1.5', '2', '2.5'])
ax.minorticks_off()
ax.set_xlabel(r'rRNA operon copy number, $g$', fontsize=11)
ax.set_ylabel(r'Time-averaged rRNA:rDNA, $\bar{\phi}$', fontsize=11)
ax.set_ylim(phi.min() - 0.3, phi.max() + 0.2)
ax.legend(loc='upper left', fontsize=9, frameon=False)
ax.text(
    0.97, 0.05, r'slope $=%.2f$, $P=%.3f$' % (fit.slope, fit.pvalue), transform=ax.transAxes, ha='right', fontsize=11
)
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=7)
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

genera = sorted(set(gen))
genomes = {
    r['name']: ast.literal_eval(r['sum16slist'])
    for r in csv.DictReader(
        open(os.path.join(config.data_directory, 'rrnDB-5.8_pantaxa_stats_NCBI.tsv')), delimiter='\t'
    )
    if r['rank'] == 'genus'
}

for x in genera:
    assert abs(numpy.mean(genomes[x]) - g[gen.index(x)]) < 0.01, x  # genus means match the regression input
rng = numpy.random.default_rng(1)
boot_slopes, boot_pvalues = [], []

for _ in range(10000):
    d = {x: numpy.mean(rng.choice(genomes[x], len(genomes[x]))) for x in genera}
    r = stats.linregress(numpy.log([d[x] for x in gen]), phi)
    boot_slopes.append(r.slope)
    boot_pvalues.append(r.pvalue)
boot_slopes, boot_pvalues = numpy.array(boot_slopes), numpy.array(boot_pvalues)

print(
    'bootstrap of genus means: median %.2f, 95%% %.2f-%.2f, >0 %.4f, P<0.05 %.2f'
    % (numpy.median(boot_slopes), *numpy.percentile(boot_slopes, [2.5, 97.5]), numpy.mean(boot_slopes > 0), numpy.mean(boot_pvalues < 0.05))
)

ax = plt.subplot2grid((1, 2), (0, 1))
lam = numpy.array([0, 0.25, 0.5, 0.75, 0.9, 1.0])
slope = numpy.array([1.7705, 1.6086, 1.4469, 1.2255, 0.9566, 0.3184])
pgls_se = numpy.array([0.3408, 0.3805, 0.4168, 0.4691, 0.5314, 0.7391])
pgls_pvalues = numpy.array([0.0035, 0.0083, 0.0178, 0.0475, 0.1318, 0.6845])

ax.axhline(0, color='0.5', lw=1)
ax.errorbar(lam, slope, yerr=1.96 * pgls_se, fmt='o-', color='k', ms=7, lw=2, capsize=4, label='PGLS slope $\\pm$ 1.96 SE')
ax.axvline(0, color='k', ls=':', lw=2, label=r'ML $\lambda$')

ax.set_xlim(-0.06, 1.06)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_ylim(-1.5, 3.4)
ax.set_xlabel(r"Pagel's $\lambda$", fontsize=11)
ax.set_ylabel(r'Slope, $\alpha$', fontsize=11)
ax.legend(loc='lower left', fontsize=9, frameon=False)
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=7)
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

fig.subplots_adjust(hspace=0.35, wspace=0.4)
fig_name = "%scopy_number_robustness.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
