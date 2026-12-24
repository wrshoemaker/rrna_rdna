"""
SI Fig. S15: data collapse is not an artifact of fitting. a) simulated non-oscillating CLR abundances; b) rescaled by
the fitted sine parameters; c) per-series correlation with the fitted sine, simulated vs observed rDNA and rRNA.
Usage: python plot_data_collapse_simulation.py   (run from scripts/)
"""

import config
import sys
import argparse
import copy
import numpy
import utils
from operator import itemgetter
import matplotlib.pyplot as plt
from matplotlib import cm, colors, ticker
from scipy import stats, signal

# numdifftools also installed
import pickle

import simulation_utils
import matplotlib.gridspec as gridspec


s_by_s, otu_labels, samples = utils.load_count_data()
metadata_dict = utils.build_metadata_dict()
sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == 'RNA')]])
minor_days, major_days, major_labels = utils.get_seasonal_tick_labels()


param_dict = pickle.load(open(simulation_utils.data_collapse_simulation_path, "rb"))


fig = plt.figure(figsize=(6, 7.6))  #
fig.subplots_adjust(bottom=0.15)
gs = gridspec.GridSpec(nrows=3, ncols=1, height_ratios=[1, 1, 1])

fig.text(0.2, 0.955, "Simulated gamma abundances\nwith constant carrying capacity", va='center', fontsize=16)

ax_data = fig.add_subplot(gs[0, :])
ax_data_rescaled = fig.add_subplot(gs[1, :])

ax_data.text(
    -0.15,
    1.09,
    utils.sub_plot_labels[0],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax_data.transAxes,
)
ax_data_rescaled.text(
    -0.15,
    1.09,
    utils.sub_plot_labels[1],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax_data_rescaled.transAxes,
)


ax_data_rescaled.xaxis.set_tick_params(labelsize=7)

ax_data.set_xlim([0, max(days)])
ax_data.set_xticks(minor_days, minor=True)
ax_data.set_xticks(major_days, minor=False)
ax_data.set_xticklabels(major_labels, minor=False, fontsize=7)
ax_data.yaxis.set_tick_params(labelsize=7)

ax_data_rescaled.xaxis.set_tick_params(labelsize=7)
ax_data_rescaled.yaxis.set_tick_params(labelsize=7)


ax_data.set_xlabel('Time (days)', fontsize=11)
ax_data_rescaled.set_xlabel('Rescaled time', fontsize=11)

ax_data.set_ylabel('CLR-transformed abund.', fontsize=10)
ax_data_rescaled.set_ylabel('Rescaled\nCLR-transformed abund.', fontsize=10)


rescaled_days_all = []
for afd_clr_otu_idx in range(len(param_dict['clr'])):

    clr = numpy.asarray(param_dict['clr'][afd_clr_otu_idx])
    amp = param_dict['amp_mle'][afd_clr_otu_idx]
    freq = param_dict['freq_mle'][afd_clr_otu_idx]
    phase = param_dict['phase_mle'][afd_clr_otu_idx]
    param_mean = param_dict['param_mean_mle'][afd_clr_otu_idx]

    rescaled_clr = (clr - numpy.log(param_mean)) / amp
    rescaled_days = days * freq + phase

    if max(rescaled_days) > 100:
        continue

    ax_data.plot(days, clr, lw=0.4, alpha=0.4, color='k')  # , zorder=5-sine_param_combo_idx)
    ax_data.scatter(days, clr, s=1, alpha=0.4, color='k', zorder=2)

    ax_data_rescaled.plot(rescaled_days, rescaled_clr, lw=0.4, alpha=0.4, color='k')  # , zorder=5-sine_param_combo_idx)
    ax_data_rescaled.scatter(rescaled_days, rescaled_clr, s=1, alpha=0.4, color='k', zorder=2)

    rescaled_days_all.extend(rescaled_days.tolist())


rescaled_days_range = numpy.linspace(min(rescaled_days_all), max(rescaled_days_all), 1000)

ax_data_rescaled.plot(rescaled_days_range, numpy.sin(rescaled_days_range), lw=2, c='k', label='Sine function')
ax_data_rescaled.legend(loc='upper left', fontsize=6)


# c) Revision: how closely does each series follow its own fitted sine after rescaling? Per-series correlation between
# the rescaled abundance and sin(rescaled time), for the simulated non-oscillating series and for the observed rDNA and
# rRNA series (same fitter, sine_mle_fast). Pooled variance explained by the sine: 1 - Var(z - sin)/Var(z), z centred.
import sine_parameter_utils


def collapse_stats(series):
    """For a list of (days, log abundance, fitted parameters): per-series correlation of the rescaled abundance with
    the fitted sine, and the variance explained when all series are pooled."""
    r, z_all, u_all = [], [], []
    for t, y, p in series:
        z = (y - numpy.log(p['param_mean'])) / p['amp']
        u = numpy.sin(p['freq'] * t + p['phase'])
        r.append(numpy.corrcoef(z, u)[0, 1])
        z_all.append(z - z.mean())
        u_all.append(u)
    z_all, u_all = numpy.concatenate(z_all), numpy.concatenate(u_all)
    return numpy.asarray(r), 1 - numpy.var(z_all - u_all) / numpy.var(z_all)


keys = ['amp', 'freq', 'phase', 'param_mean']
sim_series = [
    (days, numpy.asarray(param_dict['clr'][i]), {k: param_dict['%s_mle' % k][i] for k in keys})
    for i in range(len(param_dict['clr']))
]
r_sim, ve_sim = collapse_stats(sim_series)
P_obs = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
obs = {}
for dt in ['DNA', 'RNA']:
    ser = [
        (
            numpy.asarray(P_obs['data']['days'][dt][k], float),
            numpy.asarray(P_obs['data']['clr_afd'][dt][k], float),
            {q: P_obs['%s_mle' % q][dt][k] for q in keys},
        )
        for k in range(len(P_obs['otu_labels']))
    ]
    obs[dt] = collapse_stats(ser)

ax_c = fig.add_subplot(gs[2, :])
ax_c.text(
    -0.15,
    1.09,
    utils.sub_plot_labels[2],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax_c.transAxes,
)
bins = numpy.linspace(0, 1, 26)
ax_c.hist(
    r_sim,
    bins=bins,
    histtype='stepfilled',
    color='0.75',
    label='Simulated, non-oscillating (%d%%)' % round(100 * ve_sim),
)
ax_c.hist(
    obs['DNA'][0],
    bins=bins,
    histtype='step',
    lw=2,
    color='#87CEEB',
    label='Observed rDNA (%d%%)' % round(100 * obs['DNA'][1]),
)
ax_c.hist(
    obs['RNA'][0],
    bins=bins,
    histtype='step',
    lw=2,
    color='#FF6347',
    ls='--',
    label='Observed rRNA (%d%%)' % round(100 * obs['RNA'][1]),
)
ax_c.set_xlim([0, 1])
ax_c.xaxis.set_tick_params(labelsize=7)
ax_c.yaxis.set_tick_params(labelsize=7)
ax_c.set_xlabel('Correlation between rescaled abundance\nand fitted sine function, per ASV', fontsize=10)
ax_c.set_ylabel('Number of ASVs', fontsize=10)
ax_c.legend(
    loc='upper right', fontsize=6, title='(variance explained by sine, pooled)', title_fontsize=6, frameon=False
)
print(
    'corr median: sim %.2f (%.2f-%.2f), DNA %.2f (%.2f-%.2f), RNA %.2f (%.2f-%.2f); pooled VE sim %.3f DNA %.3f RNA %.3f; n sim %d'
    % (
        numpy.median(r_sim),
        r_sim.min(),
        r_sim.max(),
        numpy.median(obs['DNA'][0]),
        obs['DNA'][0].min(),
        obs['DNA'][0].max(),
        numpy.median(obs['RNA'][0]),
        obs['RNA'][0].min(),
        obs['RNA'][0].max(),
        ve_sim,
        obs['DNA'][1],
        obs['RNA'][1],
        len(r_sim),
    )
)

fig.subplots_adjust(hspace=0.5, wspace=0.3)
fig_name = "%sdata_collapse_simulation.png" % config.analysis_directory
fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()


# print(param_dict.keys())
