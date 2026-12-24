"""
SI figure: profile-likelihood confidence sets of the oscillation timescale tau for every ASV (single panel).
Points: maximum likelihood estimates, filled where the calibrated AR(1)-null test gives P < 0.05
(data/revision_lrt_ar1_calibrated.jsonl), open otherwise.
Reads data/revision_tau_profile.jsonl (r4b_tau_profile.py, beta_joint profiles).
Output: analysis/tau_profile.png/.pdf (SI Fig. tau_profile)
"""

import os, sys, json, numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

color_dna, color_rna = '#87CEEB', '#FF6347'
COL = {'DNA': color_dna, 'RNA': color_rna}
TAUS = numpy.exp(numpy.linspace(numpy.log(70), numpy.log(550), 160))
profiles = {
    (r['asv'], r['dtype']): r
    for r in map(json.loads, open(os.path.join(config.data_directory, 'revision_tau_profile.jsonl')))
}
# calibrated AR(1)-null oscillation test (r4f/r4g, merged by r0_prepare_inputs.py lrt): filled = P < 0.05, open = not significant
P_cal = {
    (r['asv'], r['dtype']): r['p_ar1_calibrated']
    for r in map(json.loads, open(os.path.join(config.data_directory, 'revision_lrt_ar1_calibrated.jsonl')))
}
n_asv = max(k for k, _ in profiles) + 1

fig = plt.figure(figsize=(11.5, 4.8))
ax = plt.subplot2grid((1, 1), (0, 0))
for lo, hi in [(300, 430), (150, 230)]:
    ax.axhspan(lo, hi, color='0.92', zorder=0)

for k in range(n_asv):
    for dt, off in [('DNA', -0.17), ('RNA', 0.17)]:
        r = profiles[(k, dt)]
        iv = r['ci_beta_joint']
        if len(iv) > 1:  # disjoint pieces of one confidence set: join them with a thin dotted line
            ax.plot([k + 1 + off] * 2, [iv[0][0], iv[-1][1]], color=COL[dt], lw=0.9, ls=':', zorder=1)
        for a, b in iv:
            ax.plot([k + 1 + off] * 2, [a, max(b, a * 1.006)], color=COL[dt], lw=2.2, zorder=2)
            for v in (a, max(b, a * 1.006)):
                ax.plot([k + 1 + off - 0.09, k + 1 + off + 0.09], [v, v], color=COL[dt], lw=1.6, zorder=2)
        sig = P_cal[(k, dt)] < 0.05
        ax.scatter(k + 1 + off, r['tau_mle'], s=16, facecolor='k' if sig else 'white', edgecolor='k', lw=1, zorder=3)

ax.set_yscale('log')
ax.set_yticks([70, 90, 120, 180, 270, 365, 550])
ax.set_yticklabels(['70', '90', '120', '180', '270', '365', '550'])
ax.minorticks_off()
ax.set_ylim(65, 600)
ax.set_xlim(0.4, n_asv + 0.6)
ax.set_xticks(range(1, n_asv + 1))
ax.set_xlabel('ASV', fontsize=12)
ax.set_ylabel(r'Oscillation timescale, $\tau^{\mathrm{env}}$ (days)', fontsize=12)
ax.plot([], [], color=color_dna, lw=2.2, label='rDNA')
ax.plot([], [], color=color_rna, lw=2.2, label='rRNA')
ax.scatter([], [], s=16, facecolor='k', edgecolor='k', lw=1, label=r'MLE, $P < 0.05$')
ax.scatter([], [], s=16, facecolor='white', edgecolor='k', lw=1, label='MLE, not significant')
ax.legend(loc='lower left', fontsize=11, frameon=False, ncol=4)

fig.subplots_adjust(hspace=0.35, wspace=0.4)
fig_name = "%stau_profile.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
