"""
Revised Fig. 3, drawn at final print size (17.8 cm wide; tick labels 6 pt, axis labels 7 pt) and assembled.
  a  model (analysis/fig3a_model.png, typeset from scripts/fig3a_model.tex with xelatex, rasterized at 600 dpi)
  Observations
  b  size of the fluctuations about the fitted oscillations: SD of eps, rRNA vs rDNA, per ASV
  c  correlation of the rRNA and rDNA fluctuations, r_hat, per ASV
  d  autocorrelation of the fluctuations, eps (rDNA, rRNA) and xi = eps_rRNA - eps_rDNA: medians over ASVs and exponentials
     at the median Ornstein-Uhlenbeck correlation times (data/revision_ou_residuals.json)
  e  variance of rDNA, rRNA and rRNA:rDNA between ASVs (time averages) and within ASVs over time
  Predictions (lines or markers) against observations
  f  distribution of rRNA:rDNA within ASVs, pooled, with the independent and correlated predictions from the oscillating-mean
     fits (revision/r4l_phi_distribution_oscillating.py)
  g  seasonal amplitude of rRNA:rDNA per ASV, observed vs predicted (revision/r4m_ratio_extra_predictions.py)
  h  autocorrelation of rRNA:rDNA, median over ASVs, with the median independent and correlated predictions
Outputs: analysis/fig3_panel_*.png and the assembled analysis/fig3_formatted_revised.png.
Usage: python plot_fig3_revised.py   (run from scripts/)
"""

import os, sys, json, re
import numpy
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib.font_manager as fm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, 'revision'))
import plot_revision_main_panels as M
import r4l_phi_distribution_oscillating as r4l

config, utils, fits, n_asv = M.config, M.utils, M.param_dict, M.n_asv
color_dna, color_rna = utils.dna_rna_color_dict['DNA'], utils.dna_rna_color_dict['RNA']
analysis_dir = config.analysis_directory
DPI = 600
PANEL = (2.3, 2.05)  # inches, final size of each data panel
TICK, LAB, LEG = 6, 7, 5.5


def new_panel():
    """Create one print-size panel (figure and axes) with the shared tick and spine widths."""
    fig, ax = plt.subplots(figsize=PANEL)
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.2, top=0.9)
    ax.tick_params(labelsize=TICK, length=2.5, width=0.6, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    return fig, ax


def color_label(ax, which, text, fontsize, **kw):
    """Axis label or title with 'rRNA' in red and 'rDNA' in blue (matplotlib colors whole strings only, so the label is
    drawn as pieces on one baseline, placed from the extent of the normal label, which is kept for layout but hidden).
    """
    fig = ax.figure
    fig.set_dpi(DPI)  # measure text at the resolution it is saved at
    parts = []
    for seg in re.split(r'(\$[^$]*\$)', text):
        if seg.startswith('$'):
            parts.append((seg, 'k'))
            continue
        for tok in re.split(r'(rRNA|rDNA)', seg):
            if tok:
                parts.append((tok, color_rna if tok == 'rRNA' else color_dna if tok == 'rDNA' else 'k'))
    # move leading spaces to the end of the previous piece (rotated text draws a leading space wider than it measures)
    for i in range(1, len(parts)):
        t, c = parts[i]
        n = len(t) - len(t.lstrip(' '))
        if n:
            parts[i - 1] = (parts[i - 1][0] + ' ' * n, parts[i - 1][1])
            parts[i] = (t[n:], c)
    lab = {'x': ax.set_xlabel, 'y': ax.set_ylabel, 'title': ax.set_title}[which](text, fontsize=fontsize, **kw)
    r = fig.canvas.get_renderer()
    fig.canvas.draw()
    bb = lab.get_window_extent(r)
    lab.set_color('none')
    rot = 90 if which == 'y' else 0

    def width(t):
        # advance of t along the text direction, measured in the same orientation and alignment as the pieces
        """Width (or height, for rotated text) of string t in display units, measured as it is drawn."""
        ext = lambda u: fig.text(
            0, 0, u, fontsize=fontsize, rotation=rot, rotation_mode='anchor', ha='left', va='baseline'
        )
        tmp = ext(t + '|')
        bar = ext('|')
        e1, e2 = tmp.get_window_extent(r), bar.get_window_extent(r)
        tmp.remove()
        bar.remove()
        return (e1.y1 - e2.y1) if rot else (e1.x1 - e2.x1)

    tmp = fig.text(0, 0, text, fontsize=fontsize, va='baseline')
    descent = -tmp.get_window_extent(r).y0
    tmp.remove()
    inv = fig.transFigure.inverted()
    prefix = ''
    for t, col in parts:
        off = width(prefix) if prefix else 0.0
        if which == 'y':
            xy = inv.transform((bb.x1 - descent, bb.y0 + off))
            fig.text(
                xy[0],
                xy[1],
                t,
                color=col,
                fontsize=fontsize,
                rotation=90,
                rotation_mode='anchor',
                ha='left',
                va='baseline',
            )
        else:
            xy = inv.transform((bb.x0 + off, bb.y0 + descent))
            fig.text(xy[0], xy[1], t, color=col, fontsize=fontsize, ha='left', va='baseline')
        prefix += t


def save(fig, name):
    """Save a panel as analysis/<name>.png at DPI dots per inch and return the file path."""
    fig.savefig(analysis_dir + name + '.png', format='png', dpi=DPI)  # fixed size, no tight bbox, so panels align
    plt.close(fig)
    return analysis_dir + name + '.png'


# d) autocorrelation of the fluctuations
ou_fits = {
    (r['asv'], r['dtype']): r
    for r in json.load(open(os.path.join(config.data_directory, 'revision_ou_residuals.json')))
}
n_lag = 13


def residual(k, dt):
    """Residuals of CLR abundance about the fitted oscillation for ASV index k and data type dt ('DNA' or 'RNA'),
    sorted by day; returns (days, residuals)."""
    t = numpy.asarray(fits['data']['days'][dt][k], float)
    y = numpy.asarray(fits['data']['clr_afd'][dt][k], float)
    r = (
        y
        - numpy.log(fits['param_mean_mle'][dt][k])
        - fits['amp_mle'][dt][k] * numpy.sin(fits['freq_mle'][dt][k] * t + fits['phase_mle'][dt][k])
    )
    o = numpy.argsort(t)
    return t[o], r[o]


def acf(z):
    """Sample autocorrelation of z at lags 0 to n_lag - 1 (in samples)."""
    z = z - z.mean()
    return numpy.array([1.0] + [numpy.sum(z[L:] * z[:-L]) / numpy.sum(z * z) for L in range(1, n_lag)])


acfs = {'DNA': [], 'RNA': [], 'XI': []}
for k in range(n_asv):
    t, rD = residual(k, 'DNA')
    _, rR = residual(k, 'RNA')
    acfs['DNA'].append(acf(rD))
    acfs['RNA'].append(acf(rR))
    acfs['XI'].append(acf(rR - rD))
lags = numpy.arange(n_lag) * numpy.median(numpy.diff(t))
tau = {dt: numpy.median([ou_fits[(k + 1, dt)]['theta_d'] for k in range(n_asv)]) for dt in acfs}
lag_grid = numpy.linspace(0, lags[-1], 200)
fig, ax = new_panel()
ax.axhline(0, color='k', lw=0.5, zorder=0)
for dt, col, mk, ls, lab in [
    ('DNA', color_dna, 'o', '-', 'rDNA'),
    ('RNA', color_rna, 'o', '--', 'rRNA'),
    ('XI', 'k', 'D', '-', 'rRNA:rDNA'),
]:
    ax.plot(lag_grid, numpy.exp(-lag_grid / tau[dt]), color=col, lw=1.2, ls=ls, zorder=3)
    ax.scatter(
        lags,
        numpy.median(acfs[dt], 0),
        s=12,
        marker=mk,
        color=col,
        edgecolors='k',
        linewidths=0.4,
        zorder=4,
        label=lab + r' ($\tau$ = %.1f d)' % tau[dt],
    )
ax.set_xlim(-2, lags[-1] + 2)
ax.set_ylim(-0.15, 1.05)
ax.set_xlabel(r'Time difference (days), $\Delta t$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel('Autocorrelation of fluctuations', fontsize=LAB, labelpad=1.5)
leg = ax.legend(loc='upper right', fontsize=LEG, frameon=False, handletextpad=0.2, borderaxespad=0.3)
for txt, col in zip(leg.get_texts(), [color_dna, color_rna, 'k']):
    txt.set_color(col)
f_d = save(fig, 'fig3_panel_d_fluctuation_autocorrelation')

# b) size of the fluctuations, and c) their correlation, per ASV
sd = {dt: [] for dt in ['DNA', 'RNA']}
r_hat = []
for k in range(n_asv):
    _, rD = residual(k, 'DNA')
    _, rR = residual(k, 'RNA')
    sd['DNA'].append(rD.std())
    sd['RNA'].append(rR.std())
    r_hat.append(numpy.corrcoef(rR, rD)[0, 1])
sd = {dt: numpy.array(v) for dt, v in sd.items()}
r_hat = numpy.array(r_hat)
fig, ax = new_panel()
lim = [0, max(sd['DNA'].max(), sd['RNA'].max()) * 1.1]
ax.plot(lim, lim, color='k', ls='--', lw=0.6, zorder=1, label='1:1')
ax.scatter(sd['DNA'], sd['RNA'], s=12, color='k', zorder=3)
ax.set_xlim(lim)
ax.set_ylim(lim)
color_label(ax, 'x', r'Std. dev. of rDNA fluctuations, $\varepsilon$', LAB, labelpad=1.5)
color_label(ax, 'y', r'Std. dev. of rRNA fluctuations, $\varepsilon$', LAB, labelpad=1.5)
ax.set_title('Size of the fluctuations', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handlelength=1.5)
f_b = save(fig, 'fig3_panel_b_fluctuation_size')
print(
    'fluctuation SD rRNA / rDNA: median %.2f (range %.2f-%.2f)'
    % (numpy.median(sd['RNA'] / sd['DNA']), (sd['RNA'] / sd['DNA']).min(), (sd['RNA'] / sd['DNA']).max())
)

fig, ax = new_panel()
ax.hist(r_hat, numpy.linspace(0.5, 1, 11), color='0.6', edgecolor='k', linewidth=0.5)
ax.axvline(numpy.median(r_hat), color='k', ls='--', lw=0.8, label=r'Median $\hat{r}$ = %.2f' % numpy.median(r_hat))
ax.set_xlim(0.5, 1)
ax.set_xlabel(r'Correlation of fluctuations, $\hat{r}$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel('Number of ASVs', fontsize=LAB, labelpad=1.5)
color_label(ax, 'title', 'rRNA vs. rDNA fluctuations', LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handlelength=1.5)
f_c = save(fig, 'fig3_panel_c_fluctuation_correlation')
print('r_hat: median %.2f, range %.2f-%.2f' % (numpy.median(r_hat), r_hat.min(), r_hat.max()))

# e) variance between and within ASVs
clr_rna = numpy.asarray(fits['data']['clr_afd']['RNA'])
clr_dna = numpy.asarray(fits['data']['clr_afd']['DNA'])
between = numpy.array([numpy.var(X.mean(1)) for X in [clr_dna, clr_rna, clr_rna - clr_dna]])
within = numpy.array([numpy.mean(X.var(1)) for X in [clr_dna, clr_rna, clr_rna - clr_dna]])
fig, ax = new_panel()
x = numpy.arange(3)
ax.bar(x, between, color=[color_dna, color_rna, 'k'], width=0.6)
ax.bar(x, within, bottom=between, color='0.86', width=0.6)
ax.set_xticks(x)
ax.set_xticklabels(['rDNA', 'rRNA', 'rRNA:rDNA'], fontsize=LAB)
for tl, col in zip(ax.get_xticklabels(), [color_dna, color_rna, 'k']):
    tl.set_color(col)
ax.set_ylim(0, (between + within).max() * 1.3)
ax.set_ylabel('Variance (CLR)', fontsize=LAB, labelpad=1.5)
ax.legend(
    handles=[Patch(color='k', label='Between ASVs (colored)'), Patch(color='0.86', label='Within ASVs, over time')],
    loc='upper right',
    fontsize=LEG,
    frameon=False,
    handlelength=1.2,
    borderaxespad=0.3,
)
f_e = save(fig, 'fig3_panel_e_variance')

# f) distribution of rRNA:rDNA within ASVs, pooled
bins = numpy.linspace(-8, 8, 161)
centers = (bins[1:] + bins[:-1]) / 2
obs_z, h_ind, h_dep = [], numpy.zeros(len(centers)), numpy.zeros(len(centers))
acf_obs, acf_ind, acf_dep = [], [], []
for k in range(n_asv):
    phi, phi_ind, phi_dep, _, _ = r4l.simulate(k)
    m, s = phi.mean(), phi.std()
    obs_z.append((phi - m) / s)
    h_ind += numpy.histogram((phi_ind.ravel() - m) / s, bins, density=True)[0] / n_asv
    h_dep += numpy.histogram((phi_dep.ravel() - m) / s, bins, density=True)[0] / n_asv
    x_days, o, pi_, pd_ = M.phi_acf_curves(k)
    acf_obs.append(o)
    acf_ind.append(pi_)
    acf_dep.append(pd_)
obs_z = numpy.concatenate(obs_z)
hist_density, e = numpy.histogram(obs_z, 30, density=True)
bin_centers = (e[1:] + e[:-1]) / 2
fig, ax = new_panel()
ax.scatter(bin_centers[hist_density > 0], hist_density[hist_density > 0], s=12, facecolors='none', edgecolors='k', linewidths=0.8, zorder=3, label='Observed')
ax.plot(centers, numpy.where(h_ind > 0, h_ind, numpy.nan), color='k', ls=':', lw=1.6, label='Predicted, independent')
ax.plot(centers, numpy.where(h_dep > 0, h_dep, numpy.nan), color='k', ls='-', lw=1.2, label='Predicted, correlated')
ax.set_yscale('log')
ax.set_ylim(hist_density[hist_density > 0].min() / 3, hist_density.max() * 30)
ax.set_xlim(-6.5, 6.5)
color_label(ax, 'x', r'Rescaled rRNA:rDNA within ASV, $\phi$', LAB, labelpad=1.5)
ax.set_ylabel('Probability density', fontsize=LAB, labelpad=1.5)
ax.set_xticks([-6, -4, -2, 0, 2, 4, 6])
ax.set_title('Pooled over ASVs', fontsize=LAB, pad=2)
ax.legend(loc='upper left', fontsize=LEG, frameon=False, handletextpad=0.3, borderaxespad=0.3)
f_f = save(fig, 'fig3_panel_f_distribution')

# g) seasonal amplitude of rRNA:rDNA per ASV
AMP = json.load(open(os.path.join(config.data_directory, 'revision_ratio_extra_predictions.json')))['amplitude']
a_obs = numpy.array([r['obs'] for r in AMP])
fig, ax = new_panel()
for key, col, mk in [('ind', '0.6', 's'), ('dep', 'k', 'o')]:
    ax.scatter(a_obs, [r[key + '_median'] for r in AMP], s=10, marker=mk, color=col, zorder=3)
ax.plot([0.07, 12], [0.07, 12], color='k', ls='--', lw=0.6, zorder=1)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(0.08, 1)
ax.set_ylim(0.07, 12)
ax.set_xlabel(r'Observed seasonal amplitude, $A_{\phi}$', fontsize=LAB, labelpad=1.5)
ax.set_ylabel(r'Predicted amplitude, $A_{\phi}$', fontsize=LAB, labelpad=1.5)
ax.set_title('Per ASV', fontsize=LAB, pad=2)
ax.legend(
    handles=[
        Line2D([], [], marker='s', ls='', color='0.6', ms=3, label='Independent'),
        Line2D([], [], marker='o', ls='', color='k', ms=3, label='Correlated'),
        Line2D([], [], color='k', ls='--', lw=0.6, label='1:1'),
    ],
    loc='upper left',
    fontsize=LEG,
    frameon=False,
    handletextpad=0.2,
)
f_g = save(fig, 'fig3_panel_g_seasonal_amplitude')

# h) autocorrelation of rRNA:rDNA, median over ASVs
fig, ax = new_panel()
ax.axhline(0, color='k', lw=0.5, zorder=0)
ax.scatter(x_days, numpy.median(acf_obs, 0), s=5, c='k', zorder=3, label='Observed')
ax.plot(x_days, numpy.median(acf_ind, 0), color='k', ls=':', lw=1.6, label='Predicted, independent')
ax.plot(x_days, numpy.median(acf_dep, 0), color='k', ls='-', lw=1.2, label='Predicted, correlated')
ax.set_xlim(-5, x_days[-1] + 5)
ax.set_ylim(-0.6, 1.05)
ax.set_xlabel(r'Time difference (days), $\Delta t$', fontsize=LAB, labelpad=1.5)
color_label(ax, 'y', 'rRNA:rDNA autocorrelation', LAB, labelpad=1.5)
ax.set_title('Median over ASVs', fontsize=LAB, pad=2)
f_h = save(fig, 'fig3_panel_h_autocorrelation')
print(
    'fig3e median at lags 0-6:',
    numpy.round(numpy.median(acf_obs, 0)[:7], 2),
    numpy.round(numpy.median(acf_dep, 0)[:7], 2),
)

# assembly at 600 dpi, 17.8 cm wide: a and the observations (2 x 2) on top, the predictions (1 x 3) below
page_width_px = int(round(17.8 / 2.54 * DPI))
panel_w_px, panel_h_px = int(PANEL[0] * DPI), int(PANEL[1] * DPI)
width_panel_a, gap, header_height, box_line_width, pad = 1290, 30, 110, 8, 30
H_obs = header_height + 2 * panel_h_px + 3 * pad
H_pred = header_height + panel_h_px + 2 * pad
page_height_px = H_obs + gap + H_pred
canvas = Image.new('RGB', (page_width_px, page_height_px), 'white')
draw = ImageDraw.Draw(canvas)
f_letter = ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold')), 100)
f_head = ImageFont.truetype(fm.findfont('DejaVu Sans'), 66)
f_head_a = ImageFont.truetype(fm.findfont('DejaVu Sans'), 58)


def box(x0, y0, x1, y1):
    """Draw a rounded rectangle (panel group frame) on the assembled figure."""
    draw.rounded_rectangle([x0, y0, x1, y1], radius=25, outline='black', width=box_line_width)


def header(x0, x1, y, parts, font=None):
    """Write a centered header between x0 and x1 at height y; parts is a list of (text, color) pieces."""
    font = font or f_head
    tw = sum(draw.textlength(t, font=font) for t, _ in parts)
    xx = (x0 + x1) / 2 - tw / 2
    for t, col in parts:
        draw.text((xx, y), t, font=font, fill=col)
        xx += draw.textlength(t, font=font)


def put(f, letter, x, y):
    """Paste the panel image file f at pixel position (x, y) and write its letter above it."""
    canvas.paste(Image.open(f).convert('RGB'), (x, y))
    draw.text((x + 5, y - 20), letter, font=f_letter, fill='black')


rna_col, dna_col = color_rna, color_dna
half_line = box_line_width // 2
# a
box(half_line, half_line, width_panel_a, H_obs - half_line)
draw.text((40, 15), 'a', font=f_letter, fill='black')
header(130, width_panel_a - 20, 40, [('Predicting ', 'black'), ('rRNA', rna_col), (':', 'black'), ('rDNA', dna_col)], f_head_a)
header(
    130,
    width_panel_a - 20,
    115,
    [('from separate ', 'black'), ('rRNA', rna_col), (' and ', 'black'), ('rDNA', dna_col), (' fits', 'black')],
    f_head_a,
)
panel_a = Image.open(os.path.join(analysis_dir, 'fig3a_model.png')).convert('RGB')
panel_a = panel_a.crop(ImageOps.invert(panel_a.convert('L')).point(lambda v: 255 if v > 10 else 0).getbbox())
scale = min((width_panel_a - 80) / panel_a.width, (H_obs - 330) / panel_a.height, 1.0)
panel_a = panel_a.resize((int(panel_a.width * scale), int(panel_a.height * scale)), Image.LANCZOS)
canvas.paste(panel_a, ((width_panel_a - panel_a.width) // 2, 230 + ((H_obs - 230) - panel_a.height) // 2))
# observations, 2 x 2
x0 = width_panel_a + gap
col_width = (page_width_px - half_line - x0) // 2
box(x0, half_line, page_width_px - half_line, H_obs - half_line)
header(x0, page_width_px, 25, [('Observations', 'black')])
for i, (letter, f) in enumerate([('b', f_b), ('c', f_c), ('d', f_d), ('e', f_e)]):
    r_, c_ = divmod(i, 2)
    put(f, letter, x0 + c_ * col_width + (col_width - panel_w_px) // 2, header_height + pad + r_ * (panel_h_px + pad))
# predictions, 1 x 3
y0 = H_obs + gap
col_width_pred = (page_width_px - 2 * half_line) // 3
box(half_line, y0, page_width_px - half_line, page_height_px - half_line)
header(0, page_width_px, y0 + 25, [('Predictions (lines and markers) against observations', 'black')])
for i, (letter, f) in enumerate([('f', f_f), ('g', f_g), ('h', f_h)]):
    put(f, letter, half_line + i * col_width_pred + (col_width_pred - panel_w_px) // 2, y0 + header_height + pad // 2)
out = analysis_dir + 'fig3_formatted_revised.png'
canvas.save(out, dpi=(DPI, DPI))
print(out, canvas.size)
