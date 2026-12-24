"""
SI figure: the shared CLR normalizing term Omega(t) = ln G_rRNA(t) - ln G_rDNA(t).
a) Omega(t) over the sampling period; b) Pearson correlation of Omega(t) with phi_i(t) per ASV;
c) scaled sensitivity contrast (ratio - rDNA; median difference / IQR of rDNA sensitivity, as in gam_core.R)
   per predictor with the full CLR reference and with ASV 1 excluded from the reference (single-predictor GAMs).
(The raw and SD-scaled contrasts against the circular-shift null are in main Fig. 5c, plot_revision_main_panels.py.)
Inputs: data/revision_gam/{omega.csv, data_for_gam_small.csv, sens_one_at_a_time.csv, sens_ref_excl_asv1.csv}
Output: analysis/omega.png/.pdf (SI Fig. omega)
"""

import os, sys, numpy, pandas
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

color_dna = '#87CEEB'
gam_dir = os.path.join(config.data_directory, 'revision_gam')
omega = pandas.read_csv(os.path.join(gam_dir, 'omega.csv'))['omega'].to_numpy()
gam_data = pandas.read_csv(os.path.join(gam_dir, 'data_for_gam_small.csv'), index_col=0).T
days = gam_data['days'].astype(float).to_numpy()
asvs = sorted({c[:7] for c in gam_data.columns if c.startswith('ASV_')})
r = []
for a in asvs:
    phi = gam_data[a + '_rna_dna'].astype(float).to_numpy()
    ok = numpy.isfinite(phi) & numpy.isfinite(omega)
    r.append(numpy.corrcoef(phi[ok], omega[ok])[0, 1])
r = numpy.array(r)
var_ratio = numpy.median([numpy.nanvar(omega) / numpy.nanvar(gam_data[a + '_rna_dna'].astype(float)) for a in asvs])
print(
    'Omega SD %.2f range %.2f to %.2f; corr median %.2f range %.2f to %.2f; var ratio median %.1f'
    % (numpy.nanstd(omega), numpy.nanmin(omega), numpy.nanmax(omega), numpy.median(r), r.min(), r.max(), var_ratio)
)

ENV = [
    'water_temp',
    'specific_conductivity',
    'salinity',
    'total_nitrogen',
    'total_phosphorus',
    'doc',
    'secchi_depth',
    'ph',
    'dissolved_oxygen',
]
LAB = {
    'water_temp': 'Water temperature',
    'specific_conductivity': 'Specific conductivity',
    'salinity': 'Salinity',
    'total_nitrogen': 'Total nitrogen',
    'total_phosphorus': 'Total phosphorus',
    'doc': 'DOC',
    'secchi_depth': 'Secchi depth',
    'ph': 'pH',
    'dissolved_oxygen': 'Dissolved oxygen',
}


def scaled(path):
    """Scaled sensitivity contrast of rRNA:rDNA relative to rDNA for each environmental variable, read from a GAM
    sensitivity table in the GAM data directory."""
    s = pandas.read_csv(os.path.join(gam_dir, path))
    out = {}
    for p in ENV:
        d = s[(s.predictor == p) & (s.dtype == 'dna')].set_index('asv_id')['mean_abs_deriv']
        a = s[(s.predictor == p) & (s.dtype == 'rna_dna')].set_index('asv_id')['mean_abs_deriv'].reindex(d.index)
        q = numpy.quantile(d, [0.25, 0.75], method='linear')  # R quantile type 7
        out[p] = numpy.median(a - d) / (q[1] - q[0])
    return out


full, excl = scaled('sens_one_at_a_time.csv'), scaled('sens_ref_excl_asv1.csv')
for p in ENV:
    print('%-22s full %+.2f  excl ASV1 %+.2f' % (p, full[p], excl[p]))

fig = plt.figure(figsize=(15, 4.2))
ax = plt.subplot2grid((1, 9), (0, 0), colspan=4)
ax.axhline(0, color='0.6', lw=1, ls=':')
ax.plot(days, omega, color='k', lw=1.4, marker='o', ms=3)
minor_days, major_days, major_labels = utils.get_seasonal_tick_labels()
ax.set_xlim([0, max(days)])
ax.set_xticks(minor_days, minor=True)
ax.set_xticks(major_days, minor=False)
ax.set_xticklabels(major_labels, minor=False, fontsize=7)
ax.yaxis.set_tick_params(labelsize=7)
ax.set_xlabel('Time (days)', fontsize=11)
ax.set_ylabel(r'Shared CLR term, $\Omega(t)$', fontsize=11)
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

axb = plt.subplot2grid((1, 9), (0, 4), colspan=2)
axb.hist(r, bins=numpy.linspace(-0.5, 0.5, 21), histtype='step', color='k', lw=2)
axb.axvline(0, color='0.6', lw=1, ls=':')
axb.set_xlim(-0.5, 0.5)
axb.xaxis.set_tick_params(labelsize=7)
axb.yaxis.set_tick_params(labelsize=7)
axb.set_xlabel(r'Correlation of $\Omega(t)$ with $\phi_i(t)$', fontsize=11)
axb.set_ylabel('Number of ASVs', fontsize=11)
axb.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[1],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=axb.transAxes,
)

axc = plt.subplot2grid((1, 9), (0, 7), colspan=2)
y = numpy.arange(len(ENV))[::-1]
axc.axvline(0, color='0.6', lw=1, ls=':')
axc.scatter([full[p] for p in ENV], y, s=55, color='k', zorder=3, label='Full reference')
axc.scatter([excl[p] for p in ENV], y, s=55, facecolor='white', edgecolor='k', lw=1.4, zorder=4, label='ASV 1 excluded')
axc.set_yticks(y)
axc.set_yticklabels([LAB[p] for p in ENV], fontsize=11)
axc.set_xlim(-1.6, 0.4)
axc.xaxis.set_tick_params(labelsize=7)
axc.set_xlabel('Scaled sensitivity contrast,\nrRNA:rDNA $-$ rDNA', fontsize=12)
axc.legend(loc='lower left', bbox_to_anchor=(-0.05, 1.0), fontsize=10, frameon=False, ncol=1)
axc.text(
    -1.05,
    1.07,
    utils.sub_plot_labels[2],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=axc.transAxes,
)

fig.subplots_adjust(hspace=0.35, wspace=1.6)
fig_name = "%somega.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
