"""
Shared helpers for figures drawn at final print size (17.8 cm page width): panel size, font sizes, 600 dpi saving, and
axis labels / titles with 'rRNA' in red and 'rDNA' in blue (color_label).  Used by plot_fig4_revised.py; the same helpers
are defined inside plot_fig3_revised.py.
"""

import os, sys, re
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, utils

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
