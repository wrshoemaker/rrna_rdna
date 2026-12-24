"""
Per-ASV supplementary table (Reviewer A-T4/T5). Writes data/revision_table_S_asv.tsv.
Joins: sine fits (param_otu_mle_dict.pickle), tau profile CIs (revision_tau_profile.jsonl, beta_joint),
AR(1)-null LRT (revision_lrt_ar1.jsonl: noise from residuals about the sine, anticonservative;
revision_lrt_ar1_calibrated.jsonl: noise from residuals about the constant mean, size 0.05, with BH across 42 series), shared-period lag (revision_shared_period_lag.jsonl),
rRNA-rDNA residual correlation and Var(phi) (revision_independence.json), rrnDB genus copy number,
Ornstein-Uhlenbeck correlation times of the residuals and of xi = resid(rRNA) - resid(rDNA) (revision_ou_residuals.json, r8).
"""

import os, sys, json, pickle, numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import utils, config, sine_parameter_utils

data_dir = config.data_directory
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
tax = utils.build_taxonomy_dict()
copy_numbers = {}
for line in open(os.path.join(data_dir, 'rrnDB-5.8_pantaxa_stats_NCBI.tsv')).read().splitlines()[1:]:
    f = line.split('\t')
    if f[1] == 'genus':
        copy_numbers[f[2]] = (float(f[8]), int(f[3]))
tau = {(r['asv'], r['dtype']): r for r in map(json.loads, open(os.path.join(data_dir, 'revision_tau_profile.jsonl')))}
bootstrap_path = os.path.join(
    data_dir, 'revision_tau_ar1_boot.jsonl'
)  # r4k_tau_ar1_bootstrap.py: 95% percentile CI of tau under AR(1) fluctuations
boot = {(r['asv'], r['dtype']): r for r in map(json.loads, open(bootstrap_path))} if os.path.exists(bootstrap_path) else {}
ar1p = os.path.join(data_dir, 'revision_lrt_ar1.jsonl')
ar1 = {(r['asv'], r['dtype']): r for r in map(json.loads, open(ar1p))} if os.path.exists(ar1p) else {}
cal_p = os.path.join(data_dir, 'revision_lrt_ar1_calibrated.jsonl')
cal = {(r['asv'], r['dtype']): r for r in map(json.loads, open(cal_p))} if os.path.exists(cal_p) else {}
lag = {r['asv']: r for r in map(json.loads, open(os.path.join(data_dir, 'revision_shared_period_lag.jsonl')))}
ind = {r['asv']: r for r in json.load(open(os.path.join(data_dir, 'revision_independence.json')))}
import csv

profile_path = os.path.join(
    data_dir, 'gam_results', '07_gam_diagnostics.csv'
)  # joint by-dtype GAM (compare_gam_analysis.R); ASV_00k = pickle index k-1
gam = {r['asv_id']: r for r in csv.DictReader(open(profile_path))} if os.path.exists(profile_path) else {}
pfmt = lambda p, n: '<%g' % (1.0 / n) if p <= 1.0 / (n + 1) + 1e-12 else '%.3g' % p  # P at the bootstrap floor
ou_fits = {(r['asv'], r['dtype']): r for r in json.load(open(os.path.join(data_dir, 'revision_ou_residuals.json')))}
civ = lambda iv: ';'.join('%.0f-%.0f' % (a, b) for a, b in iv)
cols = ['ASV', 'sequence', 'phylum', 'family', 'genus', 'rrnDB_genus_copy_number', 'rrnDB_n_genomes']
for dt in ['rDNA', 'rRNA']:
    cols += [
        '%s_%s' % (dt, c)
        for c in [
            'A',
            'tau_d',
            'tau_95CI_d',
            'tau_95CI_AR1boot_d',
            'psi_rad',
            'K0',
            'beta_joint',
            'sigma_joint',
            'beta_S7',
            'beta_corrected',
            'LRT_P_iid',
            'LRT_P_AR1_sine_resid',
            'LRT_P_AR1_calibrated',
            'LRT_BH_AR1_calibrated',
            'OU_tau_c_d',
            'OU_tau_c_95CI_d',
        ]
    ]
cols += [
    'shared_tau_d',
    'shared_period_lag_d',
    'CCF_peak_lag_d',
    'resid_corr_rRNA_rDNA',
    'Var_phi_obs',
    'Var_phi_pred_indep',
    'Var_phi_pred_corr',
    'GAM_dev_expl_pct',
    'OU_tau_c_xi_d',
    'OU_tau_c_xi_95CI_d',
]
out = ['\t'.join(cols)]
for k, seq in enumerate(fits['otu_labels']):
    t = tax[seq]
    g = t['genus']
    row = [
        'ASV_%03d' % (k + 1),
        seq,
        t['phylum'],
        t['family'],
        g,
        '%.2f' % copy_numbers[g][0] if g in copy_numbers else 'NA',
        str(copy_numbers[g][1]) if g in copy_numbers else 'NA',
    ]
    for dt in ['DNA', 'RNA']:
        a = ar1.get((k, dt))
        row += [
            '%.3f' % fits['amp_mle'][dt][k],
            '%.0f' % (2 * numpy.pi / fits['freq_mle'][dt][k]),
            civ(tau[(k, dt)]['ci_beta_joint']),
            civ([boot[(k, dt)]['ci']]) if (k, dt) in boot else 'NA',
            '%.3f' % fits['phase_mle'][dt][k],
            '%.3g' % fits['param_mean_mle'][dt][k],
            '%.3f' % fits['beta_joint'][dt][k],
            '%.3f' % fits['sigma_joint'][dt][k],
            '%.3f' % fits['beta'][dt][k],
            '%.3f' % fits['beta_corrected'][dt][k],
            pfmt(fits['lrt_pvalue'][dt][k], 1000),
            pfmt(a['p_ar1'], 200) if a else 'NA',
        ]
        c = cal.get((k, dt))
        row += [pfmt(c['p_ar1_calibrated'], c['n_rep']), '%.3f' % c['q_ar1_calibrated']] if c else ['NA', 'NA']
        o = ou_fits[(k + 1, dt)]
        row += ['%.1f' % o['theta_d'], '%.1f-%.1f' % (o['theta_lo'], o['theta_hi'])]
    L, I = lag[k + 1], ind[k + 1]
    row += [
        '%.0f' % L['tau'],
        '%.1f' % L['lag_days'],
        '%.1f' % L['ccf_lag_days'],
        '%.2f' % I['r_resid'],
        '%.3f' % I['var_obs'],
        '%.3f' % I['var_ind'],
        '%.3f' % I['var_cor'],
        gam.get('ASV_%03d' % (k + 1), {}).get('dev_expl_pct', 'NA'),
    ]
    o = ou_fits[(k + 1, 'XI')]
    row += ['%.1f' % o['theta_d'], '%.1f-%.1f' % (o['theta_lo'], o['theta_hi'])]
    out.append('\t'.join(row))
open(os.path.join(data_dir, 'revision_table_S_asv.tsv'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(l[:200] for l in out[:3]))
print(len(out) - 1, 'rows,', len(cols), 'columns; AR1 present:', bool(ar1))
