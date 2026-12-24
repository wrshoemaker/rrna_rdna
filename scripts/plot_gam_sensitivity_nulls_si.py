"""
SI figure: sensitivity contrasts relative to rDNA with their null distributions (complements Fig. 5c).
a) rRNA:rDNA and rRNA against all environmental variables jointly shifted in time (39 shifts): is the lower
   sensitivity of rRNA:rDNA, or any difference of rRNA, specific to the measured variables?
b) the same contrasts with each sensitivity divided by the standard deviation of its response, against the nulls used in
   Fig. 5c: rRNA:rDNA against rRNA circularly shifted relative to rDNA (99 shifts), rRNA against the environment shift.
Bars: central 95% of each null distribution (gray, rRNA:rDNA; pink, rRNA).  One-sided tests (rRNA:rDNA lower, rRNA
higher than rDNA); filled markers: P < 0.05 after Benjamini-Hochberg correction across the nine variables.
Inputs: data/revision_gam/env_shift_null.csv, env_shift_null_summary.csv (gam/r3i_env_shift_null.R),
shift_null_std_long.csv, sens_dna_std.csv, sens_std_summary.csv (gam/r3k_shift_null_std.R),
env_shift_null_std_long.csv (gam/r3l_env_shift_null_std.R).
Output: analysis/gam_sensitivity_nulls.png.  Usage: python plot_gam_sensitivity_nulls_si.py   (run from scripts/)
"""

import os, sys, csv
import numpy, pandas
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

gam_dir = os.path.join(config.data_directory, 'revision_gam')
color_rna = utils.dna_rna_color_dict['RNA']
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
    q = p[o] * len(p) / numpy.arange(1, len(p) + 1)
    q = numpy.minimum.accumulate(q[::-1])[::-1]
    out = numpy.empty_like(q)
    out[o] = numpy.minimum(q, 1)
    return dict(zip(env_variables, out))


# observed contrasts and the environment-shift null
env_null = list(csv.DictReader(open(os.path.join(gam_dir, 'env_shift_null.csv'))))
row0 = [r for r in env_null if int(float(r['shift'])) == 0][0]
obs = {p: {k: float(row0[p + '__contrast_' + k]) for k in ['ratio', 'rna']} for p in env_variables}
env_shift = {
    p: {
        k: numpy.array([float(r[p + '__contrast_' + k]) for r in env_null if int(float(r['shift'])) != 0])
        for k in ['ratio', 'rna']
    }
    for p in env_variables
}

# circular shift of rRNA against rDNA, raw and scaled by the response SD
long_null = pandas.read_csv(os.path.join(gam_dir, 'shift_null_std_long.csv'))
dna_sens = pandas.read_csv(os.path.join(gam_dir, 'sens_dna_std.csv'))
circ = {}
for p in env_variables:
    d = dna_sens[dna_sens.predictor == p].set_index('asv')
    d_raw, d_std = d.sens, d.sens / d.sd
    iqr_raw = numpy.subtract(*numpy.quantile(d_raw, [0.75, 0.25]))
    iqr_std = numpy.subtract(*numpy.quantile(d_std, [0.75, 0.25]))
    st = {}
    for shift, g_ in long_null[long_null.predictor == p].groupby('shift'):
        g_ = g_.set_index('asv').reindex(d_raw.index)
        st[shift] = (numpy.median(g_.sens - d_raw) / iqr_raw, numpy.median(g_.sens / g_.sd - d_std) / iqr_std)
    null = numpy.array([v for k_, v in st.items() if k_ != 0])
    circ[p] = dict(obs_std=st[0][1], null_raw=null[:, 0], null_std=null[:, 1])

# SD-scaled rRNA contrast under the environment shift (gam/r3l_env_shift_null_std.R)
env_std = pandas.read_csv(os.path.join(gam_dir, 'env_shift_null_std_long.csv'))
rna_std = {}
for p in env_variables:
    st = {}
    for shift, g_ in env_std[env_std.predictor == p].groupby('shift'):
        w = g_.assign(z=g_.sens / g_.sd).pivot(index='asv', columns='dtype', values='z')
        st[shift] = numpy.median(w.rna - w.dna) / numpy.subtract(*numpy.quantile(w.dna, [0.75, 0.25]))
    null = numpy.array([v for k_, v in st.items() if k_ != 0])
    rna_std[p] = dict(obs=st[0], null=null, p=(1 + numpy.sum(null >= st[0])) / (1 + len(null)))
std_summary = pandas.read_csv(os.path.join(gam_dir, 'sens_std_summary.csv')).set_index('predictor')
env_summary = pandas.read_csv(os.path.join(gam_dir, 'env_shift_null_summary.csv')).set_index('predictor')
q_ratio_circ = bh([std_summary.raw_p[p] for p in env_variables])
q_ratio_env = bh([env_summary.ratio_minus_dna_p_lower[p] for p in env_variables])
q_rna_env = bh([env_summary.rna_minus_dna_p_upper[p] for p in env_variables])
q_std_circ = bh([std_summary.std_p[p] for p in env_variables])
q_rna_std_env = bh([rna_std[p]['p'] for p in env_variables])
rank = sorted(env_variables, key=lambda p: obs[p]['ratio'])

GRAY, PINK = '0.8', '#fcc9bf'


def draw(ax, rows, xlabel):
    """rows: list of (offset, color, null colour, function p -> (observed, null, q))."""
    ax.axvline(0, color='k', lw=2.5, ls=':', zorder=0)
    for pi, p in enumerate(rank[::-1]):
        for off, col, ncol, f in rows:
            o, null, q = f(p)
            lo, hi = numpy.percentile(null, [2.5, 97.5])
            ax.plot([lo, hi], [pi + off] * 2, color=ncol, lw=6, solid_capstyle='butt', zorder=1)
            ax.scatter(o, pi + off, s=55, color=col if q < 0.05 else 'white', edgecolors=col, linewidths=1.2, zorder=4)
    ax.set_ylim(len(rank) - 0.5, -0.5)
    ax.set_yticks([])
    ax.tick_params(axis='y', length=0)
    xlim = ax.get_xlim()
    xr = xlim[1] - xlim[0]
    tick_end = xlim[0] - 0.018 * xr
    for pi, p in enumerate(rank[::-1]):
        for off, col, ncol, f in rows:
            ax.plot(
                [xlim[0], tick_end], [pi + off] * 2, color=col, lw=2, clip_on=False, zorder=5, solid_capstyle='butt'
            )
        ax.text(
            tick_end - 0.015 * xr,
            pi,
            utils.env_variable_no_unit_label_abbrev_dict[p],
            ha='right',
            va='center',
            fontsize=10,
            rotation=45,
            rotation_mode='anchor',
            clip_on=False,
        )
    ax.set_xlim(xlim)
    for pi in range(len(rank) - 1):
        ax.axhline(pi + 0.5, color='k', lw=1, ls=':', zorder=1)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.xaxis.set_tick_params(labelsize=8)


fig = plt.figure(figsize=(11, 6.5))

ax = plt.subplot2grid((1, 2), (0, 0))
draw(
    ax,
    [
        (-0.18, 'k', GRAY, lambda p: (obs[p]['ratio'], env_shift[p]['ratio'], q_ratio_env[p])),
        (0.18, color_rna, PINK, lambda p: (obs[p]['rna'], env_shift[p]['rna'], q_rna_env[p])),
    ],
    'Median scaled difference in sensitivity\nrelative to rDNA',
)
ax.set_title('Environmental variables shifted in time', fontsize=12)

ax = plt.subplot2grid((1, 2), (0, 1))
draw(
    ax,
    [
        (-0.18, 'k', GRAY, lambda p: (circ[p]['obs_std'], circ[p]['null_std'], q_std_circ[p])),
        (0.18, color_rna, PINK, lambda p: (rna_std[p]['obs'], rna_std[p]['null'], q_rna_std_env[p])),
    ],
    'Median scaled difference in sensitivity relative\nto rDNA, each divided by the SD of its response',
)
ax.set_title('Sensitivity divided by response SD', fontsize=12)

fig.legend(
    handles=[
        Patch(color=color_rna, label='rRNA'),
        Patch(color='k', label='rRNA:rDNA'),
        plt.scatter([], [], color='grey', s=55, label=r'$P < 0.05$ (BH-FDR)'),
        plt.scatter([], [], color='white', s=55, edgecolors='grey', linewidths=1.2, label=r'$P \nless 0.05$'),
        Line2D([], [], color=GRAY, lw=6, label='Null, central 95%'),
    ],
    loc='lower center',
    bbox_to_anchor=(0.5, 0.97),
    ncol=5,
    frameon=False,
    fontsize=9,
)
fig.subplots_adjust(wspace=0.45)
fig_name = "%sgam_sensitivity_nulls.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
print(fig_name)
for p in rank:
    print('%-22s scaled rRNA %.2f p %.3f q %.3f' % (p, rna_std[p]['obs'], rna_std[p]['p'], q_rna_std_env[p]))
for p in rank:
    print(
        '%-22s ratio %.2f  q_circ %.3f  q_env %.3f | rRNA %.2f q_env %.3f | scaled %.2f p %.2f q %.3f'
        % (
            p,
            obs[p]['ratio'],
            q_ratio_circ[p],
            q_ratio_env[p],
            obs[p]['rna'],
            q_rna_env[p],
            circ[p]['obs_std'],
            std_summary.std_p[p],
            q_std_circ[p],
        )
    )
