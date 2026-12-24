"""
Revision analysis 4a (Reviewer A-E6): robustness of the operon copy number vs time-averaged rRNA:rDNA regression.
Same inputs as plot_copy_number_vs_rna_dna_ratio.py (genus-level rrnDB mean copy number; ASVs whose genus is in rrnDB).
"""

import os, sys, itertools, pickle, numpy
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import utils, sine_parameter_utils

tax = utils.build_taxonomy_dict()
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
rows = {}
for line in open(os.path.join(utils.config.data_directory, 'rrnDB-5.8_pantaxa_stats_NCBI.tsv')).read().splitlines()[1:]:
    f = line.split('\t')
    if f[1] == 'genus':
        rows[f[2]] = (
            float(f[8]),
            float(f[9]) if f[9] not in ('', 'NA') else numpy.nan,
            int(f[3]),
        )  # mean, sd, n genomes
keep = [
    (k, tax[l]['genus'], tax[l].get('family', '?')) for k, l in enumerate(fits['otu_labels']) if tax[l]['genus'] in rows
]
g = numpy.array([rows[ge][0] for _, ge, _ in keep])
gsd = numpy.array([rows[ge][1] for _, ge, _ in keep])
phi = numpy.array(
    [
        numpy.mean(numpy.array(fits['data']['clr_afd']['RNA'][k]) - numpy.array(fits['data']['clr_afd']['DNA'][k]))
        for k, _, _ in keep
    ]
)
x = numpy.log(g)
print(
    'n = %d ASVs in %d genera / %d families'
    % (len(keep), len({ge for _, ge, _ in keep}), len({fa for _, _, fa in keep}))
)
for (k, ge, fa), gi, si, ph in zip(keep, g, gsd, phi):
    print(
        '  ASV %2d  %-18s %-18s copy number %.2f (sd %.2f, %d genomes)  mean phi %+.2f'
        % (k + 1, fa[:18], ge[:18], gi, si, rows[ge][2], ph)
    )
ols = stats.linregress(x, phi)
print(
    '\nOLS: slope (alpha) = %.2f, SE %.2f, t = %.2f, df = %d, P = %.4f, r2 = %.3f'
    % (ols.slope, ols.stderr, ols.slope / ols.stderr, len(x) - 2, ols.pvalue, ols.rvalue**2)
)
perm = [stats.linregress(x, numpy.array(p)).slope for p in itertools.permutations(phi)]
print(
    'exact permutation P (|slope| >= observed, all %d permutations) = %.4f'
    % (len(perm), numpy.mean(numpy.abs(perm) >= abs(ols.slope) - 1e-12))
)
rho = stats.spearmanr(g, phi)
print('Spearman rho = %.2f, P = %.3f' % (rho.correlation, rho.pvalue))
print(
    'leave-one-ASV-out slopes: '
    + ', '.join('%.2f' % stats.linregress(numpy.delete(x, i), numpy.delete(phi, i)).slope for i in range(len(x)))
)
print(
    'leave-one-out P values:  '
    + ', '.join('%.3f' % stats.linregress(numpy.delete(x, i), numpy.delete(phi, i)).pvalue for i in range(len(x)))
)
rng = numpy.random.default_rng(1)
boot_slopes = []
for _ in range(10000):
    gg = numpy.clip(rng.normal(g, numpy.nan_to_num(gsd)), 1, None)
    boot_slopes.append(stats.linregress(numpy.log(gg), phi).slope)
print(
    'slope with rrnDB within-genus SD propagated: median %.2f, 95%% interval %.2f to %.2f, fraction > 0: %.3f'
    % (numpy.median(boot_slopes), *numpy.percentile(boot_slopes, [2.5, 97.5]), numpy.mean(numpy.array(boot_slopes) > 0))
)
# genus as the unit (ASVs of the same genus share one copy-number value, so they are not independent)
gen = sorted({ge for _, ge, _ in keep})
log_g_genus = numpy.array([numpy.log(rows[ge][0]) for ge in gen])
gphi = numpy.array([phi[[i for i, (_, g2, _) in enumerate(keep) if g2 == ge]].mean() for ge in gen])
ols_genus = stats.linregress(log_g_genus, gphi)
print(
    '\ngenus-level (n = %d, df = %d): slope %.2f, SE %.2f, P = %.3f'
    % (len(gen), len(gen) - 2, ols_genus.slope, ols_genus.stderr, ols_genus.pvalue)
)
perm_slopes = [stats.linregress(log_g_genus, numpy.array(p)).slope for p in itertools.permutations(gphi)]
print(
    'genus-level exact permutation P = %.3f (%d permutations)'
    % (numpy.mean(numpy.abs(perm_slopes) >= abs(ols_genus.slope) - 1e-12), len(perm_slopes))
)
for ge in gen:
    m = numpy.array([g2 != ge for _, g2, _ in keep])
    l = stats.linregress(x[m], phi[m])
    print('  drop genus %-22s slope %.2f  P = %.3f  (n = %d)' % (ge, l.slope, l.pvalue, m.sum()))
