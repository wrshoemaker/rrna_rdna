"""
Revision analysis 2b (Reviewer A-E4): cross-spectral lag on corrected data.
- sign fixed: positive lag = rRNA LEADS rDNA (the original statistic is multiplied by -1; see r2a_sign_test.py)
- 10^4 phase-randomized surrogates; the same random phases are used for all ASVs within an iteration
  (multivariate surrogates), so the global test keeps the dependence among ASVs
- window = 123 (original: a single Welch segment, coherence = 1 everywhere), 64 and 32 samples
"""

import os, sys, pickle, numpy, json
from cpsd_common import lag_stat, batch_lag_stat, phase_surrogates, DAYS_PER_SAMPLE

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
fits = pickle.load(open(os.path.join(DATA, 'param_otu_mle_dict.pickle'), 'rb'))
n_surr = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
out = {}
for w in [123, 64, 32]:
    obs, null = [], []
    for k in range(len(fits['otu_labels'])):
        rna = numpy.asarray(fits['data']['clr_afd']['RNA'][k])
        dna = numpy.asarray(fits['data']['clr_afd']['DNA'][k])
        o, coh = lag_stat(rna, dna, w)
        obs.append(-o)
        rng = numpy.random.default_rng(123456789)  # same phases for every ASV
        null.append(-batch_lag_stat(phase_surrogates(rna, n_surr, rng), dna, w))
    obs = numpy.array(obs) * DAYS_PER_SAMPLE
    null = numpy.array(null) * DAYS_PER_SAMPLE
    g_obs = numpy.nanmean(obs)
    g_null = numpy.nanmean(null, 0)
    p_glob = (1 + min((g_null >= g_obs).sum(), (g_null <= g_obs).sum())) * 2 / (n_surr + 1)
    p_asv = [
        (1 + min((null[i] >= obs[i]).sum(), (null[i] <= obs[i]).sum())) * 2 / (n_surr + 1) for i in range(len(obs))
    ]
    print(
        'window %3d: global mean rRNA lead %+.2f d (null %+.2f +/- %.2f d), two-sided P = %.3f; positive %d/21; per-ASV P<0.05: %d/21 (min P %.4f)'
        % (
            w,
            g_obs,
            numpy.nanmean(g_null),
            numpy.nanstd(g_null),
            min(p_glob, 1),
            (obs > 0).sum(),
            (numpy.array(p_asv) < 0.05).sum(),
            min(p_asv),
        )
    )
    print('   per-ASV lead (d):', ' '.join('%+.1f' % v for v in obs))
    out[w] = dict(
        obs=obs.tolist(),
        global_obs=float(g_obs),
        global_null=g_null.tolist(),
        p_global=float(min(p_glob, 1)),
        p_asv=p_asv,
    )
json.dump(out, open(os.path.join(DATA, 'revision_cpsd_redo.json'), 'w'))
