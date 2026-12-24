"""
Component panels of the revised main-text figures, drawn in the style of plot_fig_*.py (matplotlib defaults,
utils.dna_rna_color_dict colours, small tick labels, one PNG per panel at 600 dpi) for assembly into fig*_formatted.png.
Panels drawn by hand are not produced here: Fig. 3a (equations) and Fig. 4a / the left of Fig. 4b (model schematic).

  Fig. 2   fig2a.png  oscillation timescales, rDNA and rRNA
           fig2b.png  phase difference from the shared-period fits (data/revision_shared_period_lag.jsonl)
           fig2c.png  amplitudes
  Fig. 3   fig3b.png  distribution of rRNA:rDNA within ASVs vs predictions for independent and correlated rRNA and rDNA
           fig3c.png  autocorrelation of rRNA:rDNA for ASV 1 and ASV 3
           fig3d.png  variance between ASVs (time averages) and within ASVs (over time), stacked
           fig3e.png  autocorrelation of the residuals about the fitted oscillations, rDNA, rRNA and rRNA:rDNA, with
                      exponentials at the median Ornstein-Uhlenbeck correlation times (data/revision_ou_residuals.json,
                      revision/r8_ou_residuals.py)
  Fig. 4   fig4b.png  operon copy number vs time-averaged rRNA:rDNA
           fig4c_model.png  model bound on the lead of rRNA over rDNA
           fig4c_data.png   probability of detecting a lead in simulated data (revision/r7_lag_detectability.py)
  Fig. 5   fig5a.png  environmental variables over time with sine fits
           fig5b.png  sensitivity schematic
           fig5c.png  scaled sensitivity contrast of rRNA:rDNA and rRNA relative to rDNA, with the central 95% of the
                      null each is tested against (data/revision_gam/); full version: plot_gam_sensitivity_nulls_si.py
Usage: python plot_revision_main_panels.py [2 3 4 5]   (run from scripts/)
"""

import os, sys, json, pickle, re, csv
import numpy
from scipy import stats
from scipy.special import polygamma
import pandas
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils, sine_parameter_utils
import sine_mle_fast

data_dir = config.data_directory
param_dict = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
taxonomy_dict = utils.build_taxonomy_dict()
n_asv = len(param_dict['otu_labels'])
color_dna, color_rna = utils.dna_rna_color_dict['DNA'], utils.dna_rna_color_dict['RNA']
delta_t = 7.1967


def save_panel(fig, name):
    """Save a figure as analysis/<name>.png (600 dpi) and close it."""
    fig_name = "%s%s.png" % (config.analysis_directory, name)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()
    print(fig_name)


def save_panels_same_size(panels):
    """Save panels drawn on figures of the same size with one common bounding box (the union of their tight boxes),
    so the PNGs have identical pixel dimensions and the axes sit at the same position in each."""
    from matplotlib.transforms import Bbox

    boxes = []
    for fig, _ in panels:
        fig.canvas.draw()
        boxes.append(fig.get_tightbbox(fig.canvas.get_renderer()))
    union = Bbox.union(boxes).padded(0.4)
    for fig, name in panels:
        fig_name = "%s%s.png" % (config.analysis_directory, name)
        fig.savefig(fig_name, format='png', bbox_inches=union, dpi=600)
        plt.close(fig)
        print(fig_name)


def read_jsonl(name):
    """Read a JSON-lines file from the data directory into a list of dicts."""
    return [json.loads(l) for l in open(os.path.join(data_dir, name))]


timescale = {dt: 2 * numpy.pi / numpy.asarray(param_dict['freq_mle'][dt]) for dt in ['DNA', 'RNA']}
amp = {dt: numpy.asarray(param_dict['amp_mle'][dt]) for dt in ['DNA', 'RNA']}
calibrated = {(r['asv'], r['dtype']): r for r in read_jsonl('revision_lrt_ar1_calibrated.jsonl')}
significant_both = numpy.array(
    [
        calibrated[(k, 'DNA')]['p_ar1_calibrated'] < 0.05 and calibrated[(k, 'RNA')]['p_ar1_calibrated'] < 0.05
        for k in range(n_asv)
    ]
)
shared_lag = {r['asv']: r for r in read_jsonl('revision_shared_period_lag.jsonl')}
lag_days = numpy.array([shared_lag[k + 1]['lag_days'] for k in range(n_asv)])
delta_phase = numpy.array([shared_lag[k + 1]['dpsi'] for k in range(n_asv)])


###
# Fig. 2
###


def hist_with_inset(ax, x_dna, x_rna, bins, xlabel, inset_label, inset_loc):
    """Histogram of an rDNA and an rRNA parameter (step lines) with an inset scatter of rRNA against rDNA per ASV."""
    ax.hist(x_dna, bins, histtype='step', density=True, lw=2, color=color_dna, label='rDNA', zorder=3)
    ax.hist(x_rna, bins, histtype='step', density=True, lw=2, color=color_rna, label='rRNA', zorder=3)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Probability density', fontsize=12)
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)

    ax_inset = inset_axes(
        ax, width="100%", height="100%", bbox_to_anchor=inset_loc, bbox_transform=ax.transAxes, loc='upper right'
    )
    ax_inset.tick_params(labelleft=False, labelbottom=False, left=False, bottom=False)
    ax_inset.scatter(x_dna[significant_both], x_rna[significant_both], s=11, color='k', zorder=3)
    ax_inset.scatter(
        x_dna[~significant_both], x_rna[~significant_both], s=11, facecolors='white', edgecolors='k', lw=0.8, zorder=3
    )
    param_concat = numpy.concatenate([x_dna, x_rna])
    min_param, max_param = min(param_concat) * 0.8, max(param_concat) * 1.2
    ax_inset.set_xlim([min_param, max_param])
    ax_inset.set_ylim([min_param, max_param])
    ax_inset.plot([min_param, max_param], [min_param, max_param], lw=2, ls=':', c='k', zorder=1)
    ax_inset.set_xlabel(inset_label + ', rDNA', fontsize=8)
    ax_inset.set_ylabel(inset_label + ', rRNA', fontsize=8)
    rho = stats.spearmanr(x_dna, x_rna).correlation
    ax_inset.set_title(r'$\rho^{2} = $' + str(round(rho**2, 3)), fontsize=8)


def fig2():
    """Draw the panels of Fig. 2: oscillation timescales, shared-period phase differences and amplitudes."""
    panels = []

    # a) oscillation timescales
    bins = numpy.linspace(70, 550, 13)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    hist_with_inset(
        ax,
        timescale['DNA'],
        timescale['RNA'],
        bins,
        'Oscillation timescale (days), ' + r'$\tau^{\mathrm{env}}$',
        r'$\tau^{\mathrm{env}}$',
        (0.12, 0.55, 0.30, 0.35),
    )
    ax.axvline(x=365, ls='--', color='k', lw=2, label='Yearly', zorder=4)
    ax.axvline(x=365 / 2, ymax=0.45, ls=':', color='k', lw=2, label='Half-yearly', zorder=4)
    ax.set_ylim([0, ax.get_ylim()[1] * 1.5])
    ax.legend(loc='upper right', fontsize=6)
    panels.append((fig, 'fig2a'))

    # b) phase difference from the shared-period fits
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.hist(
        delta_phase,
        numpy.linspace(-numpy.pi, numpy.pi, 49),
        histtype='step',
        density=True,
        lw=2,
        fill=False,
        color='k',
        zorder=3,
    )
    z = numpy.mean(numpy.exp(1j * delta_phase))
    ax.axvline(
        x=numpy.angle(z),
        ymax=0.88,
        ls=':',
        color='k',
        lw=3,
        label='Circular mean '
        + r'$\Delta \psi$'
        + ' = '
        + str(round(numpy.angle(z), 3))
        + r' ($R$ = %.2f)' % numpy.abs(z),
        zorder=4,
    )
    y_max = ax.get_ylim()[1] * 1.15
    phase_range = numpy.linspace(-numpy.pi, numpy.pi, 1000)
    ax.fill_between(phase_range, y_max, where=phase_range > 0, facecolor=color_rna, alpha=0.5, zorder=1)
    ax.fill_between(phase_range, y_max, where=phase_range < 0, facecolor=color_dna, alpha=0.5, zorder=1)
    ax.set_ylim([0, y_max])
    ax.set_xlim([-numpy.pi, numpy.pi])
    ax.set_xticks([-numpy.pi, -0.5 * numpy.pi, 0, 0.5 * numpy.pi, numpy.pi])
    ax.set_xticklabels([r'$-\pi$', r'$-\frac{\pi}{2}$', r'0', r'$\frac{\pi}{2}$', r'$\pi$'])
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.text(
        0.81, 0.6, 'rRNA ' + r'$\rightarrow$' + ' rDNA', fontsize=10, ha='center', va='center', transform=ax.transAxes
    )
    ax.text(
        0.21, 0.6, 'rDNA ' + r'$\rightarrow$' + ' rRNA', fontsize=10, ha='center', va='center', transform=ax.transAxes
    )
    ax.set_xlabel(
        'Phase difference (shared period), ' + r'$\Delta \psi = \psi^{\mathrm{rRNA}} -\psi^{\mathrm{rDNA}}$',
        fontsize=11,
    )
    ax.set_ylabel('Probability density', fontsize=12)
    ax.legend(loc='upper left', fontsize=6)
    panels.append((fig, 'fig2b'))

    # c) amplitudes
    fig, ax = plt.subplots(figsize=(4.5, 4))
    hist_with_inset(
        ax, amp['DNA'], amp['RNA'], numpy.linspace(0, 4, 11), 'Amplitude, ' + r'$A$', r'$A$', (0.67, 0.55, 0.30, 0.35)
    )
    ax.set_ylim([0, ax.get_ylim()[1] * 1.5])
    ax.legend(loc='center right', bbox_to_anchor=(1, 0.3), fontsize=6)
    panels.append((fig, 'fig2c'))

    ###
    # Fig. 3
    ###
    save_panels_same_size(panels)


def phi_acf_curves(k, n_lag=61):
    """Observed autocorrelation of rRNA:rDNA for ASV index k and the independent and correlated predictions; lags
    converted to days."""
    t = numpy.asarray(param_dict['data']['days']['DNA'][k], float)
    y = {dt: numpy.asarray(param_dict['data']['clr_afd'][dt][k], float) for dt in ['DNA', 'RNA']}
    d = {
        dt: numpy.log(param_dict['param_mean_mle'][dt][k])
        + param_dict['amp_mle'][dt][k] * numpy.sin(param_dict['freq_mle'][dt][k] * t + param_dict['phase_mle'][dt][k])
        for dt in y
    }
    res = {dt: y[dt] - d[dt] for dt in y}
    phi = y['RNA'] - y['DNA']
    dd = d['RNA'] - d['DNA']

    def acov(z, L):
        """Sample autocovariance of z at lag L (in samples)."""
        z = z - z.mean()
        return numpy.mean(z[L:] * z[: len(z) - L]) if L else numpy.mean(z * z)

    lags = numpy.arange(n_lag)
    x_days = lags * delta_t
    obs = numpy.array([acov(phi, L) for L in lags]) / acov(phi, 0)
    d_lag = numpy.array([acov(dd, L) for L in lags])
    psi_rna, psi_dna = [float(polygamma(1, param_dict['beta_joint'][dt][k])) for dt in ['RNA', 'DNA']]
    r = numpy.corrcoef(res['RNA'], res['DNA'])[0, 1]
    var_dep = psi_rna + psi_dna - 2 * r * numpy.sqrt(psi_rna * psi_dna)
    xi = res['RNA'] - res['DNA']
    xi = xi - xi.mean()
    a = max(numpy.sum(xi[1:] * xi[:-1]) / numpy.sum(xi * xi), 0.0)
    a_r, a_d = param_dict['amp_mle']['RNA'][k], param_dict['amp_mle']['DNA'][k]
    w_r, w_d = param_dict['freq_mle']['RNA'][k], param_dict['freq_mle']['DNA'][k]
    pred_ind = (a_r**2 / 2 * numpy.cos(w_r * x_days) + a_d**2 / 2 * numpy.cos(w_d * x_days)) / (
        (a_r**2 + a_d**2) / 2 + psi_rna + psi_dna
    )
    pred_ind[0] = 1
    pred_dep = (d_lag + var_dep * a**lags) / (d_lag[0] + var_dep)
    return x_days, obs, pred_ind, pred_dep


def fig3():

    # b) distribution of rRNA:rDNA, rescaled within each ASV, predicted from the oscillating-mean fits (same model as c):
    #    independent (random phases, independent fluctuations) and correlated (fitted phases, fluctuations correlated as
    #    the residuals of the separate fits); revision/r4l_phi_distribution_oscillating.py
    """Draw the earlier Fig. 3 panels (superseded by plot_fig3_revised.py, kept because Fig. 3 reuses phi_acf_curves)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'revision'))
    import r4l_phi_distribution_oscillating as r4l

    bins = numpy.linspace(-8, 8, 161)
    centers = (bins[1:] + bins[:-1]) / 2
    obs_z, h_ind, h_dep, vr_ind, vr_dep = [], numpy.zeros(len(centers)), numpy.zeros(len(centers)), [], []
    for k in range(n_asv):
        phi, phi_ind, phi_dep, _, _ = r4l.simulate(k)
        m, s = phi.mean(), phi.std()
        obs_z.append((phi - m) / s)
        for sim, h, vr in [(phi_ind, h_ind, vr_ind), (phi_dep, h_dep, vr_dep)]:
            h += numpy.histogram((sim.ravel() - m) / s, bins, density=True)[0] / n_asv
            vr.append(sim.var() / phi.var(ddof=1))
    obs_z = numpy.concatenate(obs_z)
    hh, e = numpy.histogram(obs_z, 30, density=True)
    cc = (e[1:] + e[:-1]) / 2

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(
        cc[hh > 0], hh[hh > 0], s=80, facecolors='none', edgecolors='k', linewidths=2, zorder=3, label='Observed'
    )
    ax.plot(centers, numpy.where(h_ind > 0, h_ind, numpy.nan), color='k', ls=':', lw=4, label='Predicted, independent')
    ax.plot(centers, numpy.where(h_dep > 0, h_dep, numpy.nan), color='k', ls='-', lw=3, label='Predicted, correlated')
    ax.set_yscale('log')
    ax.set_ylim(hh[hh > 0].min() / 3, hh.max() * 12)
    ax.set_xlim(-6.5, 6.5)
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    print(
        'fig3b predicted / observed variance, median over ASVs: independent %.1f, correlated %.2f'
        % (numpy.median(vr_ind), numpy.median(vr_dep))
    )
    ax.set_xlabel('Rescaled rRNA:rDNA within ASV, ' + r'$\phi$', fontsize=14)
    ax.set_ylabel('Probability density', fontsize=14)
    ax.set_title('All ASVs', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    save_panel(fig, 'fig3b')

    # c) autocorrelation of rRNA:rDNA for ASV 1 and ASV 3
    fig = plt.figure(figsize=(9, 4))
    for j, k in enumerate([0, 2]):
        ax = plt.subplot2grid((1, 2), (0, j))
        x_days, obs, pred_ind, pred_dep = phi_acf_curves(k)
        ax.axhline(0, color='k', lw=0.8, zorder=0)
        ax.scatter(x_days, obs, s=8, c='k', zorder=3, label='Observed')
        ax.plot(x_days, pred_ind, color='k', ls=':', lw=3, label='Predicted, independent')
        ax.plot(x_days, pred_dep, color='k', ls='-', lw=3, label='Predicted, correlated')
        ax.set_xlim(-5, x_days[-1] + 5)
        ax.set_ylim(-1.0, 1.05)
        ax.xaxis.set_tick_params(labelsize=7)
        ax.yaxis.set_tick_params(labelsize=7)
        ax.set_title('ASV %d (%s)' % (k + 1, taxonomy_dict[param_dict['otu_labels'][k]]['family']), fontsize=14)
        ax.set_xlabel(r'Time difference (days), $\Delta t$', fontsize=14)
        if j == 0:
            ax.set_ylabel(utils.sample_label_dict['ratio'] + ' autocorrelation', fontsize=14)
        else:
            ax.legend(loc='lower right', fontsize=9)
    fig.subplots_adjust(wspace=0.25)
    save_panel(fig, 'fig3c')

    # d) variance between vs within ASVs
    clr_rna = numpy.asarray(param_dict['data']['clr_afd']['RNA'])
    clr_dna = numpy.asarray(param_dict['data']['clr_afd']['DNA'])
    between, within = [], []
    for X in [clr_dna, clr_rna, clr_rna - clr_dna]:
        between.append(numpy.var(X.mean(1)))
        within.append(numpy.mean(X.var(1)))
    between, within = numpy.array(between), numpy.array(within)
    fig, ax = plt.subplots(figsize=(4, 4))
    x = numpy.arange(3)
    ax.bar(x, between, color=[color_dna, color_rna, 'k'], width=0.6)
    ax.bar(x, within, bottom=between, color='0.86', width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(['rDNA', 'rRNA', 'rRNA:rDNA'], fontsize=12)
    for tl, col in zip(ax.get_xticklabels(), [color_dna, color_rna, 'k']):
        tl.set_color(col)
    ax.set_ylim(0, (between + within).max() * 1.35)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.set_ylabel('Variance (CLR)', fontsize=14)
    ax.legend(
        handles=[
            Patch(color='k', label='Between ASVs (colored bars)'),
            Patch(color='0.86', label='Within ASVs, over time'),
        ],
        loc='upper right',
        fontsize=9,
    )
    print(
        'fig3d variance between / within ASVs: rDNA %.2f / %.2f, rRNA %.2f / %.2f, rRNA:rDNA %.2f / %.2f'
        % (between[0], within[0], between[1], within[1], between[2], within[2])
    )
    save_panel(fig, 'fig3d')

    # e) autocorrelation of the fluctuations about the fitted oscillations (as Fig. S13a)
    ou = {(r['asv'], r['dtype']): r for r in json.load(open(os.path.join(data_dir, 'revision_ou_residuals.json')))}
    n_lag = 13

    def residual(k, dt):
        """Residuals of CLR abundance about the fitted oscillation for ASV index k and data type dt, sorted by day."""
        t = numpy.asarray(param_dict['data']['days'][dt][k], float)
        y = numpy.asarray(param_dict['data']['clr_afd'][dt][k], float)
        r = (
            y
            - numpy.log(param_dict['param_mean_mle'][dt][k])
            - param_dict['amp_mle'][dt][k]
            * numpy.sin(param_dict['freq_mle'][dt][k] * t + param_dict['phase_mle'][dt][k])
        )
        o = numpy.argsort(t)
        return t[o], r[o]

    def acf(z):
        """Sample autocorrelation of z at lags 0 to 12 samples."""
        z = z - z.mean()
        return numpy.array([1.0] + [numpy.sum(z[L:] * z[:-L]) / numpy.sum(z * z) for L in range(1, n_lag)])

    acf_res = {'DNA': [], 'RNA': [], 'XI': []}
    for k in range(n_asv):
        t, r_dna = residual(k, 'DNA')
        _, r_rna = residual(k, 'RNA')
        acf_res['DNA'].append(acf(r_dna))
        acf_res['RNA'].append(acf(r_rna))
        acf_res['XI'].append(acf(r_rna - r_dna))
    lags = numpy.arange(n_lag) * numpy.median(numpy.diff(t))
    tau_c = {dt: numpy.median([ou[(k + 1, dt)]['theta_d'] for k in range(n_asv)]) for dt in acf_res}
    x_fine = numpy.linspace(0, lags[-1], 200)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    for dt, col in [('DNA', color_dna), ('RNA', color_rna), ('XI', 'k')]:
        for a_ in acf_res[dt]:
            ax.plot(lags, a_, color=col, alpha=0.15, lw=0.8, zorder=1)
    labels = {'DNA': 'rDNA', 'RNA': 'rRNA', 'XI': 'rRNA:rDNA'}
    for dt, col, mk, ls in [('DNA', color_dna, 'o', '-'), ('RNA', color_rna, 'o', '--'), ('XI', 'k', 'D', '-')]:
        ax.plot(x_fine, numpy.exp(-x_fine / tau_c[dt]), color=col, lw=3, ls=ls, zorder=3)
        ax.scatter(
            lags,
            numpy.median(acf_res[dt], 0),
            s=40,
            marker=mk,
            color=col,
            edgecolors='k',
            linewidths=0.6,
            zorder=4,
            label=labels[dt] + r', $\tau^{c} = %.1f$ d' % tau_c[dt],
        )
    ax.axhline(0, color='k', lw=0.8, zorder=0)
    ax.set_xlim(-2, lags[-1] + 2)
    ax.set_ylim(-0.4, 1.05)
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.set_xlabel(r'Time difference (days), $\Delta t$', fontsize=14)
    ax.set_ylabel('Autocorrelation of residuals', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    save_panel(fig, 'fig3e')
    print(
        'fig3e median correlation times: rDNA %.1f, rRNA %.1f, rRNA:rDNA %.1f d'
        % (tau_c['DNA'], tau_c['RNA'], tau_c['XI'])
    )


###
# Fig. 4
###


def fig4():

    # b) copy number vs time-averaged rRNA:rDNA
    """Draw the earlier Fig. 4 panels (superseded by plot_fig4_revised.py)."""
    pts = list(csv.DictReader(open(os.path.join(data_dir, 'revision_copy_number_points.tsv')), delimiter='\t'))
    g = numpy.array([float(r['copy_number']) for r in pts])
    phi = numpy.array([float(r['phi_mean']) for r in pts])
    x = numpy.log(g)
    fit = stats.linregress(x, phi)
    n = len(x)
    g_range = numpy.linspace(1, 2.5, 100)
    x_range = numpy.log(g_range)
    s = numpy.sqrt(numpy.sum((phi - fit.intercept - fit.slope * x) ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, n - 2)
    se = s * numpy.sqrt(1 / n + (x_range - x.mean()) ** 2 / numpy.sum((x - x.mean()) ** 2))
    pgls = open(os.path.join(data_dir, 'revision_pgls_copy_number.log')).read()
    pm = re.search(
        r'ML lambda ([\d.]+) \(95% profile CI ([\d.]+)-([\d.]+)\); slope ([\d.]+) \(SE ([\d.]+)\), P = ([\d.]+)', pgls
    )

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(g_range, fit.intercept + fit.slope * x_range, c='k', ls='--', lw=2, zorder=2, label='Least-squares fit')
    ax.plot(
        g_range,
        fit.intercept + fit.slope * x_range - t_crit * se,
        c='k',
        ls=':',
        lw=1.5,
        zorder=2,
        label='95% confidence hull',
    )
    ax.plot(g_range, fit.intercept + fit.slope * x_range + t_crit * se, c='k', ls=':', lw=1.5, zorder=2)
    ax.scatter(g, phi, s=25, c='k', zorder=3, label='One ASV')
    ax.text(
        0.05,
        0.72,
        r'$\rho^{2} = $' + str(round(fit.rvalue**2, 3)) + '\n' + r'$P = %.3f$' % fit.pvalue,
        transform=ax.transAxes,
        va='top',
        fontsize=9,
    )
    ax.text(
        0.97,
        0.04,
        'Phylogenetic regression:\nslope %.2f, ' % float(pm.group(4)) + r'$P = %.4f$' % float(pm.group(6)),
        transform=ax.transAxes,
        va='bottom',
        ha='right',
        fontsize=9,
    )
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.set_xlabel(r'rRNA operon copy number, $g$', fontsize=12)
    ax.set_ylabel('Time-averaged rRNA:rDNA, ' + r'$\bar{\phi}$', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, framealpha=1)
    save_panel(fig, 'fig4b')

    # c, model: the lead of rRNA over rDNA is bounded by the inverse per-capita growth rate
    detect = read_jsonl('revision_lag_detectability_shared.jsonl')
    power = {
        L: numpy.array([(r['lo'] > 0 and r['p'] < 0.05) for r in detect if r['L'] == L])
        for L in sorted({r['L'] for r in detect})
    }
    detect_L = min(L for L, v in power.items() if v.mean() >= 0.9)
    alpha_r = numpy.logspace(numpy.log10(0.02), numpy.log10(2), 300)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.axhspan(0, 60, color=color_rna, alpha=0.5, lw=0, zorder=0)
    ax.axhspan(-15, 0, color=color_dna, alpha=0.5, lw=0, zorder=0)
    ax.fill_between(
        alpha_r,
        1 / (2 * alpha_r),
        1 / alpha_r,
        color='k',
        alpha=0.15,
        lw=0,
        label=r'$1/\lambda_n$, population relaxation time',
    )
    ax.plot(alpha_r, 1 / alpha_r, 'k-', lw=2.5, label=r'Upper bound on the lead, $1/\alpha_r$')
    ax.axhline(detect_L, color='k', ls='--', lw=2, label='Smallest detectable lead (%.1f d)' % detect_L)
    ax.set_xscale('log')
    ax.set_xlim(0.02, 2)
    ax.set_ylim(-15, 55)
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(v) for v in ticks])
    ax.minorticks_off()
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.text(
        0.97, 0.62, 'rRNA ' + r'$\rightarrow$' + ' rDNA', transform=ax.transAxes, ha='right', va='center', fontsize=13
    )
    ax.text(
        0.97, 0.1, 'rDNA ' + r'$\rightarrow$' + ' rRNA', transform=ax.transAxes, ha='right', va='center', fontsize=13
    )
    ax.set_xlabel(r'Per-capita growth rate, $\alpha_r$ (d$^{-1}$)', fontsize=12)
    ax.set_ylabel(r'Phase delay (days), $\mathcal{T}$', fontsize=12)
    ax.legend(loc='upper right', fontsize=9, framealpha=1)
    save_panel(fig, 'fig4c_model')

    # c, data: probability of detecting a lead in simulated communities, and the observed lag
    rng = numpy.random.default_rng(1)
    boot = numpy.array([numpy.median(rng.choice(lag_days, n_asv)) for _ in range(20000)])
    lag_lo, lag_hi = numpy.percentile(boot, [2.5, 97.5])
    lag_med = numpy.median(lag_days)
    leads = numpy.array(sorted(power))
    pw = numpy.array([power[L].mean() for L in leads])
    nn = numpy.array([len(power[L]) for L in leads])
    ci = numpy.array([stats.beta.ppf([0.025, 0.975], p_ * n_ + 0.5, (1 - p_) * n_ + 0.5) for p_, n_ in zip(pw, nn)])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.axvspan(lag_lo, lag_hi, color='0.8', lw=0, zorder=0, label='Observed lag, 95% CI')
    ax.axvline(lag_med, color='k', ls=':', lw=2.5, label='Observed median lag (%+.1f d)' % lag_med)
    ax.errorbar(
        leads,
        pw,
        yerr=[numpy.clip(pw - ci[:, 0], 0, None), numpy.clip(ci[:, 1] - pw, 0, None)],
        fmt='o-',
        color='k',
        ms=5,
        lw=1.5,
        capsize=3,
        zorder=3,
        label='Simulated detection rate',
    )
    ax.axhline(0.05, color='k', lw=0.8, ls='--', zorder=1)
    ax.set_xlim(-1.5, 11)
    ax.set_ylim(-0.03, 1.42)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_tick_params(labelsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.set_xlabel('True rRNA lead in simulated data (days)', fontsize=12)
    ax.set_ylabel('Probability of detecting a lead', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, framealpha=1)
    save_panel(fig, 'fig4c_data')


###
# Fig. 5
###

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


def fig5():
    """Draw the panels of Fig. 5: environmental variables, the GAM sensitivity schematic and the sensitivity contrasts."""
    metadata_dict = utils.build_metadata_dict()
    s_by_s, otu_labels, samples = utils.load_count_data()
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    rna_samples = samples[sample_type == 'RNA']
    days = numpy.asarray([metadata_dict[s]['day'] for s in rna_samples])
    param_env_dict = sine_parameter_utils.load_param_env_dict()
    minor_days, major_days, major_labels = utils.get_seasonal_tick_labels()

    # a) environmental variables over time with sine fits
    fig = plt.figure(figsize=(9, 7.5))
    for i, env in enumerate(env_variables):
        ax = plt.subplot2grid((3, 3), divmod(i, 3))
        v = numpy.asarray([metadata_dict[s][env] for s in rna_samples], float)
        ok = ~numpy.isnan(v)
        ax.scatter(days[ok], v[ok], s=4, c='k', zorder=2)
        j = param_env_dict['env_variables_labels'].index(env)
        d_range = numpy.linspace(days[ok].min(), days[ok].max(), 1000)
        ax.plot(
            d_range,
            param_env_dict['amp_leastsq'][j]
            * numpy.sin(param_env_dict['freq_leastsq'][j] * d_range + param_env_dict['phase_leastsq'][j])
            + param_env_dict['param_mean_leastsq'][j],
            'k-',
            lw=1.5,
            alpha=0.9,
            zorder=1,
        )
        ax.set_xlim([0, max(days[ok])])
        ax.set_xticks(minor_days, minor=True)
        ax.set_xticks(major_days, minor=False)
        ax.set_xticklabels(major_labels, minor=False, fontsize=6)
        ax.yaxis.set_tick_params(labelsize=6)
        ax.set_ylabel(utils.env_variable_label_dict[env], fontsize=9)
        if i >= 6:
            ax.set_xlabel('Time (days)', fontsize=10)
    fig.subplots_adjust(hspace=0.35, wspace=0.45)
    save_panel(fig, 'fig5a')

    # b) schematic: rRNA and rDNA respond alike, their ratio responds little
    fig, ax = plt.subplots(figsize=(3.5, 4))
    xs = numpy.linspace(0, 1, 200)
    ax.plot(xs, 0.88 * (1 - numpy.exp(-2.8 * xs)), color=color_dna, lw=3)
    ax.plot(xs, 0.95 * (1 - numpy.exp(-2.9 * xs)), color=color_rna, lw=3)
    ax.plot(xs, 0.08 * (1 - numpy.exp(-2.8 * xs)), color='k', lw=3)
    ax.text(0.98, 0.95, 'rRNA', color=color_rna, fontsize=12, fontweight='bold', ha='right', va='bottom')
    ax.text(0.98, 0.70, 'rDNA', color=color_dna, fontsize=12, fontweight='bold', ha='right', va='top')
    ax.text(0.98, 0.15, 'rRNA:rDNA', color='k', fontsize=12, fontweight='bold', ha='right', va='bottom')
    ax.plot([0.35, 0.6, 0.6, 0.35], [0.55, 0.55, 0.73, 0.55], 'k-', lw=1.5)
    ax.text(0.47, 0.67, 'Sensitivity', rotation=40, fontsize=10, ha='center')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel('Environmental variable', fontsize=12)
    ax.set_ylabel('CLR-transformed abundance\npredicted by Generalized\nAdditive Model (GAM)', fontsize=12)
    save_panel(fig, 'fig5b')

    # c) sensitivity contrast relative to rDNA (single-response GAMs), simplified; the full version with all nulls is
    #    the SI figure drawn by plot_gam_sensitivity_nulls_si.py.  Bars: central 95% of the null distribution each
    #    contrast is tested against (rRNA:rDNA, rRNA circularly shifted against rDNA, 99 shifts, gam/r3k_shift_null_std.R;
    #    rRNA, environmental variables jointly shifted in time, gam/r3i_env_shift_null.R).  Filled: P < 0.05 (BH-FDR).
    G = os.path.join(data_dir, 'revision_gam')
    env_null = list(csv.DictReader(open(os.path.join(G, 'env_shift_null.csv'))))
    obs = {
        p: {
            k: float([r for r in env_null if int(float(r['shift'])) == 0][0][p + '__contrast_' + k])
            for k in ['ratio', 'rna']
        }
        for p in env_variables
    }
    env_shift_rna = {
        p: numpy.array([float(r[p + '__contrast_rna']) for r in env_null if int(float(r['shift'])) != 0])
        for p in env_variables
    }
    long_null = pandas.read_csv(os.path.join(G, 'shift_null_std_long.csv'))
    dna_sens = pandas.read_csv(os.path.join(G, 'sens_dna_std.csv'))
    circ_ratio = {}
    for p in env_variables:
        d_raw = dna_sens[dna_sens.predictor == p].set_index('asv').sens
        iqr_raw = numpy.subtract(*numpy.quantile(d_raw, [0.75, 0.25]))
        circ_ratio[p] = numpy.array(
            [
                numpy.median(g_.set_index('asv').reindex(d_raw.index).sens - d_raw) / iqr_raw
                for shift, g_ in long_null[long_null.predictor == p].groupby('shift')
                if shift != 0
            ]
        )
    p_ratio = pandas.read_csv(os.path.join(G, 'sens_std_summary.csv')).set_index('predictor').raw_p
    p_rna = pandas.read_csv(os.path.join(G, 'env_shift_null_summary.csv')).set_index('predictor').rna_minus_dna_p_upper

    def bh(p_):
        """Benjamini-Hochberg adjusted P-values (q-values)."""
        p_ = numpy.asarray(p_, float)
        o = numpy.argsort(p_)
        q = p_[o] * len(p_) / numpy.arange(1, len(p_) + 1)
        q = numpy.minimum.accumulate(q[::-1])[::-1]
        out = numpy.empty_like(q)
        out[o] = numpy.minimum(q, 1)
        return out

    q_ratio = dict(zip(env_variables, bh([p_ratio[p] for p in env_variables])))
    q_rna = dict(zip(env_variables, bh([p_rna[p] for p in env_variables])))
    rank = sorted(env_variables, key=lambda p: obs[p]['ratio'])
    offsets = {'ratio': -0.18, 'rna': 0.18}
    cols = {'ratio': 'k', 'rna': color_rna}
    null_cols = {'ratio': '0.8', 'rna': '#fcc9bf'}

    fig, ax = plt.subplots(figsize=(5.5, 6))
    ax.axvline(0, color='k', lw=2.5, ls=':', zorder=0)
    for pi, p in enumerate(rank[::-1]):
        for k, null, q in [('ratio', circ_ratio[p], q_ratio[p]), ('rna', env_shift_rna[p], q_rna[p])]:
            y = pi + offsets[k]
            lo, hi = numpy.percentile(null, [2.5, 97.5])
            ax.plot([lo, hi], [y, y], color=null_cols[k], lw=6, solid_capstyle='butt', zorder=1)
            ax.scatter(
                obs[p][k], y, s=55, color=cols[k] if q < 0.05 else 'white', edgecolors=cols[k], linewidths=1.2, zorder=4
            )
        print(
            'fig5c %s: rRNA:rDNA %.2f (q %.3f), rRNA %.2f (q %.3f)'
            % (p, obs[p]['ratio'], q_ratio[p], obs[p]['rna'], q_rna[p])
        )
    ax.invert_yaxis()
    ax.set_ylim(len(rank) - 0.5, -0.5)
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 0.75)
    ax.set_yticks([])
    ax.tick_params(axis='y', length=0)
    xlim = ax.get_xlim()
    xrange_ = xlim[1] - xlim[0]
    tick_end = xlim[0] - 0.018 * xrange_
    for pi, p in enumerate(rank[::-1]):
        for k in ['ratio', 'rna']:
            ax.plot(
                [xlim[0], tick_end],
                [pi + offsets[k]] * 2,
                color=cols[k],
                lw=2,
                clip_on=False,
                zorder=5,
                solid_capstyle='butt',
            )
        ax.text(
            tick_end - 0.015 * xrange_,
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
    ax.set_xlabel('Median scaled difference in sensitivity\nrelative to rDNA', fontsize=12)
    ax.xaxis.set_tick_params(labelsize=8)
    ax.legend(
        handles=[
            Patch(color=color_rna, label='rRNA'),
            Patch(color='k', label='rRNA:rDNA'),
            plt.scatter([], [], color='grey', s=45, label=r'$P < 0.05$ (BH-FDR)'),
            plt.scatter([], [], color='white', s=45, edgecolors='grey', linewidths=1.2, label=r'$P \nless 0.05$'),
            Line2D([], [], color='0.8', lw=6, label='Null, central 95%'),
        ],
        loc='lower right',
        frameon=True,
        fontsize=7,
        framealpha=1,
    )
    save_panel(fig, 'fig5c')


if __name__ == '__main__':
    which = sys.argv[1:] or ['2', '3', '4', '5']
    for w in which:
        {'2': fig2, '3': fig3, '4': fig4, '5': fig5}[w]()
