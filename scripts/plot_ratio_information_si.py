"""
SI figure: does rRNA:rDNA carry information about future rDNA beyond rDNA itself? Time-reversal test
(scripts/revision/r15_ratio_time_reversal.py).
a) per ASV, T_i (t-value of xi(t_m) predicting eps_D(t_{m+1}) given eps_D(t_m)) computed forward in time, against the same
   statistic for the time-reversed series; points above the 1:1 line are ASVs for which rRNA:rDNA predicts future rDNA
   better than past rDNA.
b) mean over ASVs of forward minus reversed T_i against its exact sign-flip permutation null (one-sided P).
c) probability of detecting a coupling nu of rRNA-specific fluctuations into future rDNA (SI Eqs. null_coupled and
   coupling_effect; 500 simulated datasets per nu, sign-flip P from 4000 random sign assignments).
Input: data/revision_ratio_time_reversal.json.  Output: analysis/ratio_information.png
Usage: python plot_ratio_information_si.py   (run from scripts/)
"""

import os, sys, json, numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

results = json.load(open(os.path.join(config.data_directory, 'revision_ratio_time_reversal.json')))
horizon_1 = results['horizons'][0]
T_forward, T_reversed = numpy.array(horizon_1['T_forward']), numpy.array(horizon_1['T_reversed'])
n = len(T_forward)

fig = plt.figure(figsize=(13, 4))

# a) forward vs time-reversed T_i
ax = plt.subplot2grid((1, 3), (0, 0))
lim = [min(T_forward.min(), T_reversed.min()) - 0.5, max(T_forward.max(), T_reversed.max()) + 0.5]
ax.plot(lim, lim, ls='--', lw=1.5, c='k', zorder=1, label='1:1')
ax.scatter(T_reversed, T_forward, s=25, c='k', zorder=2)
for i in range(n):
    ax.annotate(str(i + 1), (T_reversed[i], T_forward[i]), xytext=(3, 3), textcoords='offset points', fontsize=6)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=7)
ax.set_xlabel(r'$T_i$, time reversed', fontsize=11)
ax.set_ylabel(r'$T_i$, forward in time', fontsize=11)
ax.text(
    0.97,
    0.05,
    'Forward > reversed\nfor %d/%d ASVs' % (horizon_1['n_positive'], n),
    transform=ax.transAxes,
    ha='right',
    va='bottom',
    fontsize=9,
)
ax.legend(loc='upper left', fontsize=8)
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

# b) exact sign-flip null of the mean difference
ax = plt.subplot2grid((1, 3), (0, 1))
edges = numpy.array(horizon_1['null_hist']['edges'])
counts = numpy.array(horizon_1['null_hist']['counts'], float)
ax.stairs(counts / (counts.sum() * numpy.diff(edges)), edges, color='k', lw=2, label='Sign-flip null')
ax.axvline(horizon_1['mean_Delta'], color='k', ls='--', lw=2, label='Observed')
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=7)
ax.set_xlabel('Mean forward ' + r'$-$' + ' reversed ' + r'$T_i$, ' + r'$\overline{\Delta T}$', fontsize=11)
ax.set_ylabel('Probability density', fontsize=11)
ax.text(
    0.97,
    0.95,
    r'$P = %.2f$' % horizon_1['P_greater'] + '\n(one-sided)',
    transform=ax.transAxes,
    ha='right',
    va='top',
    fontsize=10,
)
ax.legend(loc='upper left', fontsize=8)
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

# c) power of the time-reversal test
ax = plt.subplot2grid((1, 3), (0, 2))
rows = results['power']['rows']
nrep = results['power']['n_rep']
nu = numpy.array([r['nu'] for r in rows])
power = numpy.array([r['power'] for r in rows])
se = numpy.sqrt(power * (1 - power) / nrep)
ax.errorbar(
    nu, power, yerr=1.96 * se, fmt='o-', color='k', ms=5, lw=1.5, capsize=3, zorder=2, label='Time-reversal test'
)
ax.axhline(0.05, color='k', lw=0.8, ls=':', zorder=1, label=r'$\alpha = 0.05$')
ax.set_ylim(-0.03, 1.05)
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=7)
ax.set_xlabel(r'Coupling of rRNA-specific fluctuations, $\nu$', fontsize=11)
ax.set_ylabel('Probability of detection', fontsize=11)
ax.legend(loc='center right', fontsize=8)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[2],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)

fig.subplots_adjust(wspace=0.35)
fig_name = "%sratio_information.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
