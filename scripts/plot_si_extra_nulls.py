"""
Two SI figures added in the revision (22 Dec 2026):
1) sensitivity_circular_shift_null.png: scaled sensitivity contrast of rRNA:rDNA relative to rDNA (unscaled), against the
   null obtained by circularly shifting rRNA relative to rDNA (99 shifts, the same shift for every ASV; gam/r3k_shift_null_std.R,
   single-response GAMs). Bars: central 95% of the null; small points: every shift. Filled: P < 0.05 after BH across nine.
2) period_null.png: a) fitted oscillation timescales of the 42 rDNA and rRNA series against those obtained by fitting the same
   oscillating-mean gamma to series simulated under the calibrated AR(1) null (constant mean, 200 replicates per series;
   revision/r9_community_seasonality.py, data/revision_null_tau.jsonl); b) number of series with an annual period (300-430 d)
   in each null replicate against the observed number.
Usage: python plot_si_extra_nulls.py   (run from scripts/)
"""

import os, sys, json, pickle, numpy, pandas
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils, sine_parameter_utils

gam_dir = os.path.join(config.data_directory, 'revision_gam')
color_rna, color_dna = utils.dna_rna_color_dict['RNA'], utils.dna_rna_color_dict['DNA']
env_variables = [
    'doc',
    'secchi_depth',
    'ph',
    'dissolved_oxygen',
    'water_temp',
    'salinity',
    'total_nitrogen',
    'specific_conductivity',
    'total_phosphorus',
]


def bh(p):
    """Benjamini-Hochberg adjusted P-values (q-values); returns a dict keyed by environmental variable."""
    p = numpy.asarray(p, float)
    o = numpy.argsort(p)
    q_bh = p[o] * len(p) / numpy.arange(1, len(p) + 1)
    q_bh = numpy.minimum.accumulate(q_bh[::-1])[::-1]
    out = numpy.empty_like(q_bh)
    out[o] = numpy.minimum(q_bh, 1)
    return dict(zip(env_variables, out))


# ---- 1) circular-shift null, unscaled contrast
long_null = pandas.read_csv(os.path.join(gam_dir, 'shift_null_std_long.csv'))
dna_sens = pandas.read_csv(os.path.join(gam_dir, 'sens_dna_std.csv'))
res = {}
for p in env_variables:
    d = dna_sens[dna_sens.predictor == p].set_index('asv').sens
    iqr = numpy.subtract(*numpy.quantile(d, [0.75, 0.25]))
    st = {}
    for shift, g_ in long_null[long_null.predictor == p].groupby('shift'):
        st[shift] = numpy.median(g_.set_index('asv').reindex(d.index).sens - d) / iqr
    null = numpy.array([v for k, v in st.items() if k != 0])
    res[p] = dict(obs=st[0], null=null, p=(1 + numpy.sum(null <= st[0])) / (1 + len(null)))
q_bh = bh([res[p]['p'] for p in env_variables])
rank = sorted(env_variables, key=lambda p: res[p]['obs'])

fig = plt.figure(figsize=(5.5, 6.5))
ax = plt.subplot2grid((1, 1), (0, 0))
ax.axvline(0, color='k', lw=2.5, ls=':', zorder=0)
rng = numpy.random.default_rng(0)
for pi, p in enumerate(rank[::-1]):
    lo, hi = numpy.percentile(res[p]['null'], [2.5, 97.5])
    ax.plot([lo, hi], [pi, pi], color='0.8', lw=6, solid_capstyle='butt', zorder=1)
    ax.scatter(res[p]['null'], pi + rng.uniform(-0.25, 0.25, len(res[p]['null'])), s=4, color='0.55', lw=0, zorder=2)
    ax.scatter(res[p]['obs'], pi, s=55, color='k' if q_bh[p] < 0.05 else 'white', edgecolors='k', linewidths=1.2, zorder=4)
ax.set_ylim(len(rank) - 0.5, -0.5)
ax.set_yticks(range(len(rank)))
ax.set_yticklabels([utils.env_variable_no_unit_label_abbrev_dict[p] for p in rank[::-1]], fontsize=10)
for pi in range(len(rank) - 1):
    ax.axhline(pi + 0.5, color='k', lw=1, ls=':', zorder=1)
ax.set_xlabel('Median scaled difference in sensitivity\nof rRNA:rDNA relative to rDNA', fontsize=12)
ax.set_title('rRNA shifted in time relative to rDNA', fontsize=12)
ax.xaxis.set_tick_params(labelsize=7)
ax.yaxis.set_tick_params(labelsize=10)
ax.legend(
    handles=[
        Line2D([], [], marker='o', ls='', color='k', markersize=7, label=r'Observed, $P < 0.05$ (BH-FDR)'),
        Line2D([], [], marker='o', ls='', color='0.55', markersize=3, label='One shift'),
        Line2D([], [], color='0.8', lw=6, label='Null, central 95%'),
    ],
    loc='upper center',
    bbox_to_anchor=(0.45, -0.2),
    ncol=3,
    fontsize=8,
    frameon=False,
)
fig.savefig(
    config.analysis_directory + 'sensitivity_circular_shift_null.png',
    format='png',
    bbox_inches='tight',
    pad_inches=0.3,
    dpi=600,
)
plt.close(fig)
for p in rank:
    print(
        '%-22s obs %.2f  null 95%% %.2f to %.2f  max %.2f  P %.3f q %.3f'
        % (p, res[p]['obs'], *numpy.percentile(res[p]['null'], [2.5, 97.5]), res[p]['null'].min(), res[p]['p'], q_bh[p])
    )

# ---- 2) fitted periods under the AR(1) null
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
SERIES = [(k, dt) for dt in ['DNA', 'RNA'] for k in range(len(fits['otu_labels']))]
null_tau = {}
for r in map(json.loads, open(os.path.join(config.data_directory, 'revision_null_tau.jsonl'))):
    null_tau.setdefault((r['asv'], r['dtype']), []).extend(r['tau'])
obs_tau = {
    dt: numpy.array([2 * numpy.pi / fits['freq_mle'][dt][k] for k in range(len(fits['otu_labels']))]) for dt in ['DNA', 'RNA']
}
n_rep = min(len(v) for v in null_tau.values())
null_mat = numpy.array([null_tau[s][:n_rep] for s in SERIES])  # series x replicate
null_count = ((null_mat >= 300) & (null_mat <= 430)).sum(0)
obs_count = sum(((obs_tau[dt] >= 300) & (obs_tau[dt] <= 430)).sum() for dt in obs_tau)
summ = json.load(open(os.path.join(config.data_directory, 'revision_community_seasonality.json')))

fig = plt.figure(figsize=(10, 4))
ax = plt.subplot2grid((1, 2), (0, 0))
bins = numpy.arange(70, 560, 20)
ax.hist(null_mat.ravel(), bins=bins, density=True, color='0.75', label='AR(1) null', zorder=1)
ax.hist(obs_tau['DNA'], bins=bins, density=True, histtype='step', lw=2.5, color=color_dna, label='rDNA', zorder=2)
ax.hist(obs_tau['RNA'], bins=bins, density=True, histtype='step', lw=2.5, color=color_rna, label='rRNA', zorder=3)
ax.axvline(365, color='k', ls='--', lw=2)
ax.axvline(182.5, color='k', ls=':', lw=2)
ax.set_xlabel(r'Oscillation timescale (days), $\tau^{\mathrm{env}}$', fontsize=12)
ax.set_ylabel('Probability density', fontsize=12)
ax.legend(loc='upper left', fontsize=8)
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

ax = plt.subplot2grid((1, 2), (0, 1))
ax.hist(null_count, bins=numpy.arange(-0.5, 43.5, 1), color='0.75', density=True, label='AR(1) null')
ax.axvline(obs_count, color='k', lw=2.5, label='Observed (%d of 42)' % obs_count)
ax.set_xlim(-0.5, 42.5)
ax.set_xlabel('Number of rDNA and rRNA timeseries with an\nannual timescale (300\u2013430 d), of 42', fontsize=12)
ax.set_ylabel('Probability', fontsize=12)
ax.legend(loc='upper center', fontsize=8)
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
fig.subplots_adjust(wspace=0.35)
fig.savefig(config.analysis_directory + 'period_null.png', format='png', bbox_inches='tight', pad_inches=0.3, dpi=600)
plt.close(fig)
print(
    'periods: observed annual %d of 42; null mean %.2f (json %.2f), max %d over %d replicates; P %.1e'
    % (obs_count, null_count.mean(), summ['annual_null_mean'], null_count.max(), n_rep, summ['annual_null_p'])
)
