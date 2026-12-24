"""SI figure: validation of the noise-parameter estimate (SI Fig. beta_validation).
Input: data/revision_beta_validation.json (revision/r6_beta_validation.py). Output: analysis/beta_validation.png
Usage: python plot_beta_validation_si.py [input.json] [output.png]"""

import os, sys, json, numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


input_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(config.data_directory, 'revision_beta_validation.json')
OUT_PNG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(config.analysis_directory, 'beta_validation.png')


results = json.load(open(input_path))
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3dc'
A_COL = {0.0: '#9ec5f4', 0.5: '#6da7ec', 1.0: '#2a78d6', 2.0: '#1c5cab', 3.5: '#0d366b'}  # one-hue ordinal ramp
G_COL = {1.0: '#86b6ef', 7.0: '#2a78d6', 30.0: '#104281'}


def sel(**kw):
    """Select the simulation results whose fields match all keyword arguments (e.g. kind='gamma', amp=1)."""
    return [r for r in results if all(r[k] == v for k, v in kw.items())]


def band(ax, xs, groups, col, lab, key, f=lambda r, v: v):
    """Plot the median (line) and interquartile range (band) of f(result, result[key]) for each group of simulation
    results."""
    med = []
    lo = []
    hi = []
    for g in groups:
        v = numpy.array([f(r, r[key]) for r in g])
        med.append(numpy.median(v))
        lo.append(numpy.percentile(v, 25))
        hi.append(numpy.percentile(v, 75))
    ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
    ax.plot(xs, med, color=col, lw=2, marker='o', ms=4, label=lab)


fig, axs = plt.subplots(2, 3, figsize=(11, 6.8))
fig.subplots_adjust(wspace=0.32, hspace=0.45)
sigmas_gamma = sorted({r['sigma'] for r in sel(kind='gamma')})

for ax, key, title in [
    (axs[0, 0], 'sigma_S7', 'Constant-mean estimate'),
    (axs[0, 1], 'sigma_joint', 'Joint MLE of the shape'),
]:
    for A, c in A_COL.items():
        band(ax, sigmas_gamma, [sel(kind='gamma', tau=365.0, A=A, sigma=s) for s in sigmas_gamma], c, 'A = %g' % A, key)
    ax.plot([0, 1.6], [0, 1.6], ls='--', color=MUTED, lw=1)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 2.02)
    ax.set_xlabel(r'True $\sigma$')
    ax.set_ylabel(r'Inferred $\sigma$')
    ax.set_title(title, fontsize=10)
    ax.text(
        -0.1,
        1.07,
        utils.sub_plot_labels[0 if key == 'sigma_S7' else 1],
        fontsize=10,
        fontweight='bold',
        ha='center',
        va='center',
        transform=ax.transAxes,
    )

axs[0, 0].legend(
    loc='lower right',
    ncol=2,
    fontsize=7.5,
    title='Gamma, oscillating mean',
    title_fontsize=7.5,
    columnspacing=0.8,
    handlelength=1.5,
    borderaxespad=0.2,
)
ax = axs[0, 2]

for A, c in A_COL.items():
    if A == 0:
        continue
    band(
        ax,
        sigmas_gamma,
        [sel(kind='gamma', tau=365.0, A=A, sigma=s) for s in sigmas_gamma],
        c,
        'A = %g' % A,
        'A_hat',
        lambda r, v: v / r['A'],
    )

ax.axhline(1, ls='--', color=MUTED, lw=1)
ax.set_xlabel(r'True $\sigma$')
ax.set_ylabel(r'$\hat{A}\,/\,A$')
ax.set_ylim(0, 2)
ax.set_title('Amplitude recovery', fontsize=10)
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
ax.legend(fontsize=8)
sigmas_slm = sorted({r['sigma'] for r in sel(kind='slm')})
ax = axs[1, 0]

for g, c in G_COL.items():
    band(
        ax,
        sigmas_slm,
        [sel(kind='slm', tau_g=g, sigma=s) for s in sigmas_slm],
        c,
        r'$\tau^{\mathrm{growth}}$ = %g d' % g,
        'sigma_joint',
    )

ax.plot([0, 1.6], [0, 1.6], ls='--', color=MUTED, lw=1)
ax.set_xlim(0, 1.6)
ax.set_ylim(0, 2.02)
ax.set_xlabel(r'True $\sigma$')
ax.set_ylabel(r'Inferred $\sigma$ (joint MLE)')
ax.set_title('SLM simulations: noise', fontsize=10)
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
ax.legend(fontsize=8, loc='upper left', title=r'SLM, $\tau^{\mathrm{env}}$ = 365 d', title_fontsize=8)
ax = axs[1, 1]
omega_annual = 2 * numpy.pi / 365

for g, c in G_COL.items():
    band(
        ax,
        sigmas_slm,
        [sel(kind='slm', tau_g=g, sigma=s) for s in sigmas_slm],
        c,
        r'$\tau^{\mathrm{growth}}$ = %g d' % g,
        'A_hat',
        lambda r, v: v / r['A'],
    )

ax.axhline(1, ls='--', color=MUTED, lw=1)
ax.set_ylim(0, 1.6)
ax.set_xlabel(r'True $\sigma$')
ax.set_ylabel(r'$\hat{A}\,/\,A$')
ax.set_title('SLM simulations: amplitude', fontsize=10)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[4],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)
ax = axs[1, 2]

for g, c in G_COL.items():
    band(ax, sigmas_slm, [sel(kind='slm', tau_g=g, sigma=s) for s in sigmas_slm], c, r'$\tau^{\mathrm{growth}}$ = %g d' % g, 'tau_hat')

ax.axhline(365, ls='--', color=MUTED, lw=1)
ax.set_ylim(250, 480)
ax.set_xlabel(r'True $\sigma$')
ax.set_ylabel(r'$\hat{\tau}^{\mathrm{env}}$ (days)')
ax.set_title('SLM simulations: period', fontsize=10)
ax.text(
    -0.1,
    1.07,
    utils.sub_plot_labels[5],
    fontsize=10,
    fontweight='bold',
    ha='center',
    va='center',
    transform=ax.transAxes,
)

fig.savefig(OUT_PNG, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
plt.close()
