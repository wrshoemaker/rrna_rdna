"""
Revised Fig. 4 panels, drawn at final print size with matplotlib (600 dpi), one PNG per panel (analysis/fig4_panel_*.png).
The file letters are those of the drawing order; the final figure was assembled by hand:
  Fig. 4a  model (LaTeX, not drawn here)
  Fig. 4b  gene dosage across ASVs
           fig4_panel_b_dosage_prediction   time-averaged rRNA:rDNA against operon copy number for alpha > 0, = 0, < 0
           fig4_panel_d_dosage_observation  operon copy number against time-averaged rRNA:rDNA
                                            (data/revision_copy_number_points.tsv), least-squares fit with 95% confidence
                                            hull; inset: slope when each genus's copy number is the mean of a bootstrap
                                            resample of its rrnDB genomes. The phylogenetic regression is in the caption.
  Fig. 4c  does rRNA lead rDNA over time?
           fig4_panel_e_lead_prediction     the lead of rRNA over rDNA is bounded by the relaxation timescale 1 / lambda_n,
                                            with the smallest lead detectable in simulated data
                                            (data/revision_lag_detectability_shared.jsonl, revision/r7_lag_detectability.py)
           fig4_panel_f_lag_per_asv         observed lag of each ASV, sorted (data/revision_shared_period_lag.jsonl)
           fig4_panel_g_lead_detection      probability of detecting a lead in simulated data, with the observed median lag
                                            and its 95% CI
  Not in the final figure:
           fig4_panel_c_ratio_per_asv       rRNA:rDNA over time per ASV (proposed top-row panel)
Usage: python plot_fig4_revised.py (from scripts/)
"""

import os, sys, json, re, csv, ast
import numpy
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from print_figure_style import plt, new_panel, color_label, save, color_dna, color_rna, TICK, LAB, LEG
import config, pickle, sine_parameter_utils

data_dir = config.data_directory
read_jsonl = lambda name: [json.loads(l) for l in open(os.path.join(data_dir, name))]

# b) prediction: gene dosage
intercept = -1.7500593949990497
g_range = numpy.linspace(1, 4, 400)
fig, ax = new_panel()
for a_, col, lab in [
    (1, '#CC4A35', r'Superlinear, $\alpha > 0$'),
    (0, '#FF6347', r'Linear, $\alpha = 0$'),
    (-1, '#FF8A75', r'Sublinear, $\alpha < 0$'),
]:
    ax.plot(g_range, intercept + a_ * numpy.log(g_range), lw=1.4, c=col, label=lab)
ax.set_xlim(1, 4)
ax.set_xticks([1, 2, 3, 4])
ax.set_ylim(intercept - 1.6, intercept + 2.6)
ax.set_yticks([])
color_label(ax, 'x', r'rRNA operon copy number, $g$', LAB, labelpad=1.5)
color_label(ax, 'y', r'Time-averaged rRNA:rDNA, $\bar{\phi}$', LAB, labelpad=4)
ax.set_title('Prediction', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, title='Gene dosage effect', title_fontsize=LEG, frameon=False)
save(fig, 'fig4_panel_b_dosage_prediction')

# c) observation: copy number vs time-averaged rRNA:rDNA
pts = list(csv.DictReader(open(os.path.join(data_dir, 'revision_copy_number_points.tsv')), delimiter='\t'))
g = numpy.array([float(r['copy_number']) for r in pts])
phi = numpy.array([float(r['phi_mean']) for r in pts])
x = numpy.log(g)
fit = stats.linregress(x, phi)
n = len(x)
g_grid = numpy.linspace(1, 2.5, 100)
log_g_grid = numpy.log(g_grid)
s = numpy.sqrt(numpy.sum((phi - fit.intercept - fit.slope * x) ** 2) / (n - 2))
t_crit = stats.t.ppf(0.975, n - 2)
fit_se = s * numpy.sqrt(1 / n + (log_g_grid - x.mean()) ** 2 / numpy.sum((x - x.mean()) ** 2))
pgls_match = re.search(
    r'ML lambda ([\d.]+) \(95% profile CI ([\d.]+)-([\d.]+)\); slope ([\d.]+) \(SE ([\d.]+)\), P = ([\d.]+)',
    open(os.path.join(data_dir, 'revision_pgls_copy_number.log')).read(),
)
fig, ax = new_panel()
ax.plot(g_grid, fit.intercept + fit.slope * log_g_grid, c='k', ls='--', lw=1.2, zorder=2, label='Least-squares fit')
ax.plot(g_grid, fit.intercept + fit.slope * log_g_grid - t_crit * fit_se, c='k', ls=':', lw=0.9, zorder=2, label='95% confidence hull')
ax.plot(g_grid, fit.intercept + fit.slope * log_g_grid + t_crit * fit_se, c='k', ls=':', lw=0.9, zorder=2)
ax.scatter(g, phi, s=14, c='k', zorder=3, label='One ASV')
ax.text(
    0.97,
    0.03,
    r'$\rho^{2} = %.2f$, $P = %.3f$' % (fit.rvalue**2, fit.pvalue),
    transform=ax.transAxes,
    ha='right',
    va='bottom',
    fontsize=LEG,
)
ax.set_ylim(-1.5, 1.5)
ax.set_yticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
gen = [r['genus'] for r in pts]
genera = sorted(set(gen))
genomes = {
    r['name']: ast.literal_eval(r['sum16slist'])
    for r in csv.DictReader(open(os.path.join(data_dir, 'rrnDB-5.8_pantaxa_stats_NCBI.tsv')), delimiter='\t')
    if r['rank'] == 'genus'
}
rng = numpy.random.default_rng(1)
boot_slopes = []
for _ in range(10000):
    dg = {k: numpy.mean(rng.choice(genomes[k], len(genomes[k]))) for k in genera}
    boot_slopes.append(stats.linregress(numpy.log([dg[k] for k in gen]), phi).slope)
boot_slopes = numpy.array(boot_slopes)
ins = ax.inset_axes([0.63, 0.24, 0.33, 0.16])
ins.hist(boot_slopes, bins=numpy.arange(-0.5, 3.51, 0.2), histtype='stepfilled', color='0.75', lw=0)
ins.axvline(fit.slope, color='k', ls='--', lw=0.8)
ins.axvline(0, color='k', ls=':', lw=0.6)
ins.set_xlim(-0.5, 3.5)
ins.set_xticks([0, 1, 2, 3])
ins.set_yticks([])
ins.tick_params(labelsize=4.5, length=1.5, width=0.4, pad=1)
for sp in ins.spines.values():
    sp.set_linewidth(0.4)
ins.set_xlabel('Resampled slope', fontsize=4.5, labelpad=0.5)
ins.patch.set_alpha(0)
ax.set_xlabel(r'rRNA operon copy number, $g$', fontsize=LAB, labelpad=1.5)
color_label(ax, 'y', r'Time-averaged rRNA:rDNA, $\bar{\phi}$', LAB, labelpad=1.5)
ax.set_title('Observation', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handlelength=1.6, labelspacing=0.35, borderaxespad=0.3)
save(fig, 'fig4_panel_d_dosage_observation')
# c (new) observation: rRNA:rDNA on every date for each ASV with a copy number, ASVs sorted by copy number
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
asv_id = [int(r['asv']) for r in pts]
series = {
    a: numpy.array(fits['data']['clr_afd']['RNA'][a - 1]) - numpy.array(fits['data']['clr_afd']['DNA'][a - 1])
    for a in asv_id
}
order_g = sorted(range(len(pts)), key=lambda i: (g[i], phi[i]))
fig, ax = new_panel()
rng_j = numpy.random.default_rng(2)
for pos, i in enumerate(order_g, start=1):
    y = series[asv_id[i]]
    ax.scatter(
        pos + rng_j.uniform(-0.25, 0.25, len(y)),
        y,
        s=1.2,
        c='0.6',
        lw=0,
        zorder=2,
        label='One date' if pos == 1 else None,
    )
    ax.plot(
        [pos - 0.32, pos + 0.32],
        [y.mean()] * 2,
        c='k',
        lw=1.6,
        zorder=3,
        label=r'Time average, $\bar{\phi}$' if pos == 1 else None,
    )
    assert abs(y.mean() - phi[i]) < 1e-4
ax.set_xlim(0.4, len(pts) + 0.6)
ax.set_xticks(range(1, len(pts) + 1))
ax.set_xticklabels(['%g' % g[i] for i in order_g])
ax.set_ylim(-3.4, 3.9)
ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
color_label(ax, 'x', r'rRNA operon copy number, $g$', LAB, labelpad=1.5)
color_label(ax, 'y', r'rRNA:rDNA, $\phi(t)$', LAB, labelpad=1.5)
ax.set_title('Observation', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handlelength=1.6, markerscale=3)
save(fig, 'fig4_panel_c_ratio_per_asv')
print('range %.2f to %.2f' % (min(v.min() for v in series.values()), max(v.max() for v in series.values())))
print(
    'per-ASV rRNA:rDNA: %d dates, ASVs (copy number order) %s' % (len(series[asv_id[0]]), [asv_id[i] for i in order_g])
)
print(
    'copy number: OLS slope %.2f, rho2 %.3f, P %.4f; PGLS slope %s, P %s'
    % (fit.slope, fit.rvalue**2, fit.pvalue, pgls_match.group(4), pgls_match.group(6))
)
print(
    'genus bootstrap: median %.2f, 95%% %.2f-%.2f, >0 %.4f'
    % (numpy.median(boot_slopes), *numpy.percentile(boot_slopes, [2.5, 97.5]), numpy.mean(boot_slopes > 0))
)

# d) prediction: lead bounded by 1 / alpha_r
detect = read_jsonl('revision_lag_detectability_shared.jsonl')
power = {
    L: numpy.array([(r['lo'] > 0 and r['p'] < 0.05) for r in detect if r['L'] == L])
    for L in sorted({r['L'] for r in detect})
}
detect_L = min(L for L, v in power.items() if v.mean() >= 0.9)
alpha_r = numpy.logspace(numpy.log10(0.02), numpy.log10(2), 300)
fig, ax = new_panel()
ax.axhspan(0, 60, color=color_rna, alpha=0.35, lw=0, zorder=0)
ax.axhspan(-15, 0, color=color_dna, alpha=0.35, lw=0, zorder=0)
ax.fill_between(alpha_r, 1 / (2 * alpha_r), 1 / alpha_r, color='k', alpha=0.15, lw=0, label='Relaxation timescale')
ax.plot(alpha_r, 1 / alpha_r, 'k-', lw=1.4, label=r'Upper bound, $1/\alpha_r$')
ax.axhline(detect_L, color='k', ls='--', lw=1.0, label='Smallest detectable lead (%.1f d)' % detect_L)
ax.set_xscale('log')
ax.set_xlim(0.02, 2)
ax.set_ylim(-15, 55)
ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
ax.set_xticks(ticks)
ax.set_xticklabels([str(v) for v in ticks])
ax.minorticks_off()
ax.text(0.97, 0.42, 'rRNA ' + r'$\rightarrow$' + ' rDNA', transform=ax.transAxes, ha='right', va='center', fontsize=LAB)
ax.text(0.97, 0.10, 'rDNA ' + r'$\rightarrow$' + ' rRNA', transform=ax.transAxes, ha='right', va='center', fontsize=LAB)
ax.set_xlabel(r'Per-capita growth rate, $\alpha_r$ (d$^{-1}$)', fontsize=LAB, labelpad=1.5)
ax.set_ylabel(r'Phase delay (days), $\mathcal{T}$', fontsize=LAB, labelpad=1.5)
ax.set_title('Prediction', fontsize=LAB, pad=2)
ax.legend(loc='upper right', fontsize=LEG, frameon=False, handlelength=1.6, borderaxespad=0.3)
save(fig, 'fig4_panel_e_lead_prediction')

# e) observation: detection probability and the observed lag
shared = {r['asv']: r for r in read_jsonl('revision_shared_period_lag.jsonl')}
lag_days = numpy.array([shared[k]['lag_days'] for k in sorted(shared)])
order = numpy.sort(lag_days)
fig, ax = new_panel()
ax.axhspan(0, 60, color=color_rna, alpha=0.35, lw=0, zorder=0)
ax.axhspan(-20, 0, color=color_dna, alpha=0.35, lw=0, zorder=0)
ax.axhline(detect_L, color='k', ls='--', lw=1.0, label='Smallest detectable lead (%.1f d)' % detect_L)
ax.axhline(numpy.median(lag_days), color='k', ls=':', lw=1.4, label='Median lag (%.1f d)' % numpy.median(lag_days))
ax.scatter(numpy.arange(1, len(order) + 1), order, s=9, c='k', zorder=3, label='One ASV')
ax.set_xlim(0, len(order) + 1)
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_ylim(-20, 48)
ax.text(0.04, 0.50, 'rRNA ' + r'$\rightarrow$' + ' rDNA', transform=ax.transAxes, ha='left', va='center', fontsize=LAB)
ax.text(0.97, 0.10, 'rDNA ' + r'$\rightarrow$' + ' rRNA', transform=ax.transAxes, ha='right', va='center', fontsize=LAB)
ax.set_xlabel('ASVs, sorted by lag', fontsize=LAB, labelpad=1.5)
ax.set_ylabel(r'Phase delay (days), $\mathcal{T}$', fontsize=LAB, labelpad=1.5)
ax.set_title('Observation', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handlelength=1.6, borderaxespad=0.3)
save(fig, 'fig4_panel_f_lag_per_asv')
print(
    'per-ASV lags: n %d, %d positive, %d with |lag| > %.1f d'
    % (len(lag_days), numpy.sum(lag_days > 0), numpy.sum(numpy.abs(lag_days) > detect_L), detect_L)
)

rng = numpy.random.default_rng(1)
boot = numpy.array([numpy.median(rng.choice(lag_days, len(lag_days))) for _ in range(20000)])
lag_lo, lag_hi = numpy.percentile(boot, [2.5, 97.5])
lag_med = numpy.median(lag_days)
leads = numpy.array(sorted(power))
power_mean = numpy.array([power[L].mean() for L in leads])
n_reps = numpy.array([len(power[L]) for L in leads])
power_ci = numpy.array([stats.beta.ppf([0.025, 0.975], p_ * n_ + 0.5, (1 - p_) * n_ + 0.5) for p_, n_ in zip(power_mean, n_reps)])
fig, ax = new_panel()
ax.axvspan(lag_lo, lag_hi, color='0.8', lw=0, zorder=0, label='Observed lag,\n95% CI')
ax.axvline(lag_med, color='k', ls=':', lw=1.4, label='Observed median\nlag (%.1f d)' % lag_med)
ax.errorbar(
    leads,
    power_mean,
    yerr=[numpy.clip(power_mean - power_ci[:, 0], 0, None), numpy.clip(power_ci[:, 1] - power_mean, 0, None)],
    fmt='o-',
    color='k',
    ms=3,
    lw=1.0,
    elinewidth=0.8,
    capsize=1.5,
    zorder=3,
    clip_on=False,
    label='Simulated\ndetection rate',
)
ax.axhline(0.05, color='k', lw=0.6, ls='--', zorder=1)
ax.set_xlim(-1.5, 11)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
color_label(ax, 'x', 'Simulated rRNA lead (days)', LAB, labelpad=1.5)
ax.set_ylabel('Probability of detecting a lead', fontsize=LAB, labelpad=1.5)
ax.set_title('Observation', fontsize=LAB, pad=2)
ax.legend(
    loc='lower right',
    bbox_to_anchor=(1, 0.07),
    fontsize=LEG,
    frameon=False,
    handlelength=1.1,
    handletextpad=0.5,
    borderaxespad=0.3,
    labelspacing=0.4,
)
save(fig, 'fig4_panel_g_lead_detection')
print(
    'lag: median %+.2f d, 95%% CI %.2f to %.2f; smallest detectable lead %.1f d' % (lag_med, lag_lo, lag_hi, detect_L)
)
