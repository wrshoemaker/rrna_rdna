"""
Revision step 0: derived input files used by the revision analyses and figures.

  data/revision_gam/data_for_gam_small.csv   data/data_for_gam.csv with ASV ids ASV_001..ASV_021 in the order of
                                             param_otu_mle_dict.pickle and values at 4 significant figures
                                             (input of the R scripts in scripts/revision/gam/)
  data/revision_gam/omega.csv                Omega(t) = ln G_rRNA(t) - ln G_rDNA(t), the difference of the CLR
                                             normalizing terms (log geometric mean of read counts over the ASVs present
                                             in every sample), one row per sampling date in time order
  data/revision_copy_number_points.tsv       ASVs whose genus is in rrnDB 5.8: genus-level mean 16S copy number and
                                             time-averaged rRNA:rDNA (input of r4i, plot_copy_number_robustness.py, Fig. 4b)
  (mode 'lrt') data/revision_lrt_ar1_calibrated.jsonl
                                             calibrated AR(1)-null LRT per series: r4f P-values (200 replicates),
                                             replaced by r4g (10^3 replicates) where available, BH across the 42 series;
                                             also carries the iid and sine-residual AR(1) P-values (r4c)
Usage (from scripts/revision/):  python r0_prepare_inputs.py inputs [OUTDIR]   |   python r0_prepare_inputs.py lrt [OUTDIR]
OUTDIR defaults to data/ (files are written to the paths above relative to it).
"""

import os, sys, json, pickle, numpy
from scipy.stats import gmean

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import config, utils, sine_parameter_utils

data_dir = config.data_directory
mode = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else data_dir
os.makedirs(os.path.join(OUT, 'revision_gam'), exist_ok=True)
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
labels = list(fits['otu_labels'])
idx = {s: i for i, s in enumerate(labels)}

if mode == 'inputs':
    # 1. data_for_gam_small.csv
    out = []
    for line in open(os.path.join(data_dir, 'data_for_gam.csv')).read().splitlines():
        name, rest = line.split(',', 1)
        if name.startswith('ASV_'):
            seq, suffix = name[4:].split('_', 1)
            name = 'ASV_%03d_%s' % (idx[seq] + 1, suffix)
        vals = ['%.4g' % float(v) if v not in ('', 'nan', 'NA') else v for v in rest.split(',')]
        out.append(name + ',' + ','.join(vals))
    open(os.path.join(OUT, 'revision_gam', 'data_for_gam_small.csv'), 'w').write('\n'.join(out) + '\n')

    # 2. omega.csv
    s, asvs, samples = utils.load_count_data()
    md = utils.build_metadata_dict()
    st = numpy.array([md[x]['sample_type'] for x in samples])
    R, Dn = s[:, st == 'RNA'], s[:, st == 'DNA']
    keep = ((R > 0).mean(1) >= 1) & ((Dn > 0).mean(1) >= 1)
    gR = dict(zip(samples[st == 'RNA'], numpy.log(gmean(R[keep], axis=0))))
    gD = dict(zip(samples[st == 'DNA'], numpy.log(gmean(Dn[keep], axis=0))))
    dR = {md[x]['day']: x for x in gR}
    dD = {md[x]['day']: x for x in gD}
    days = sorted(set(dR) & set(dD))
    open(os.path.join(OUT, 'revision_gam', 'omega.csv'), 'w').write(
        'omega\n' + ''.join('%r\n' % round(float(gR[dR[d]] - gD[dD[d]]), 4) for d in days)
    )

    # 3. revision_copy_number_points.tsv (same selection as r4a_copy_number.py)
    tax = utils.build_taxonomy_dict()
    rows = {}
    for line in open(os.path.join(data_dir, 'rrnDB-5.8_pantaxa_stats_NCBI.tsv')).read().splitlines()[1:]:
        f = line.split('\t')
        if f[1] == 'genus':
            rows[f[2]] = (float(f[8]), float(f[9]) if f[9] not in ('', 'NA') else numpy.nan, int(f[3]))
    lines = ['asv\tsequence\tfamily\tgenus\tcopy_number\tcopy_sd\tn_genomes\tphi_mean']
    for k, l in enumerate(labels):
        ge = tax[l]['genus']
        if ge not in rows:
            continue
        phi = numpy.mean(numpy.array(fits['data']['clr_afd']['RNA'][k]) - numpy.array(fits['data']['clr_afd']['DNA'][k]))
        lines.append(
            '%d\t%s\t%s\t%s\t%.4f\t%.2f\t%d\t%.6f'
            % (k + 1, l, tax[l].get('family', '?'), ge, rows[ge][0], rows[ge][1], rows[ge][2], phi)
        )
    open(os.path.join(OUT, 'revision_copy_number_points.tsv'), 'w').write('\n'.join(lines) + '\n')
    print(
        'wrote data_for_gam_small.csv, omega.csv (%d dates), revision_copy_number_points.tsv (%d ASVs)'
        % (len(days), len(lines) - 1)
    )

elif mode == 'lrt':
    J = lambda f: [json.loads(l) for l in open(os.path.join(data_dir, f))]
    const = J('revision_lrt_ar1_const.jsonl')
    hires = {(r['asv'], r['dtype']): r for r in J('revision_lrt_ar1_const_hires.jsonl')}
    sine = {(r['asv'], r['dtype']): r for r in J('revision_lrt_ar1.jsonl')}
    rec = []
    for r in const:
        key = (r['asv'], r['dtype'])
        h = hires.get(key)
        rec.append(
            dict(
                asv=r['asv'],
                dtype=r['dtype'],
                **{'lambda': r['lambda']},
                rho_const=r['rho'],
                p_ar1_calibrated=h['p_ar1'] if h else r['p_ar1'],
                n_rep=h['n_rep'] if h else 200,
                p_ar1_sine_resid=sine[key]['p_ar1'],
                p_iid=r['p_iid'],
            )
        )
    p = numpy.array([r['p_ar1_calibrated'] for r in rec])
    m = len(p)
    o = numpy.argsort(p)
    q = numpy.empty(m)
    q[o] = numpy.minimum.accumulate((p[o] * m / numpy.arange(1, m + 1))[::-1])[::-1]
    with open(os.path.join(OUT, 'revision_lrt_ar1_calibrated.jsonl'), 'w') as fo:
        for r, qi in zip(rec, numpy.minimum(q, 1)):
            r2 = {k: r[k] for k in ('asv', 'dtype', 'lambda', 'rho_const', 'p_ar1_calibrated')}
            r2['q_ar1_calibrated'] = float(qi)
            r2.update({k: r[k] for k in ('n_rep', 'p_ar1_sine_resid', 'p_iid')})
            fo.write(json.dumps(r2) + '\n')
    print(
        'wrote revision_lrt_ar1_calibrated.jsonl: %d series, P < 0.05 for %d, BH q < 0.10 for %d'
        % (m, (p < 0.05).sum(), (q < 0.10).sum())
    )
