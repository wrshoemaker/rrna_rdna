"""
Revision analysis 10: do the Fig. 2 statistics hold for the clearly seasonal ASVs alone?
Subsets: (i) the 14 ASVs whose separately fitted periods are annual (300-430 d) in both rDNA and rRNA (the periods that are
strongly overrepresented relative to the AR(1) null, r9); (ii) the 8 ASVs significant in both under the calibrated AR(1) test.
Statistics as in plot_revision_figs_style.fig2 / the main text: Spearman rho^2 of rDNA vs rRNA period and amplitude;
circular mean and resultant length of the shared-period phase difference; median shared-period lag with a bootstrap 95% CI
(20000 resamples, seed 1) and a Wilcoxon signed-rank test.
Output: data/revision_fig2_subsets.json.  Usage: python r10_fig2_annual_subset.py  (from scripts/revision/)
"""

import os, sys, json, pickle, numpy
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config, sine_parameter_utils

data_dir = config.data_directory
fits = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
n_asv = len(fits['otu_labels'])
tau = {dt: 2 * numpy.pi / numpy.asarray(fits['freq_mle'][dt]) for dt in ['DNA', 'RNA']}
amp = {dt: numpy.asarray(fits['amp_mle'][dt]) for dt in ['DNA', 'RNA']}
cal = {(r['asv'], r['dtype']): r for r in map(json.loads, open(os.path.join(data_dir, 'revision_lrt_ar1_calibrated.jsonl')))}
lag = {}
for r in map(json.loads, open(os.path.join(data_dir, 'revision_shared_period_lag.jsonl'))):
    lag[r['asv']] = r
LAG = numpy.array([lag[k + 1]['lag_days'] for k in range(n_asv)])
DPSI = numpy.array([lag[k + 1]['dpsi'] for k in range(n_asv)])
annual = (tau['DNA'] >= 300) & (tau['DNA'] <= 430) & (tau['RNA'] >= 300) & (tau['RNA'] <= 430)
robust = numpy.array(
    [cal[(k, 'DNA')]['p_ar1_calibrated'] < 0.05 and cal[(k, 'RNA')]['p_ar1_calibrated'] < 0.05 for k in range(n_asv)]
)


def summ(m):
    """Summary of the shared-period phase differences and lags for the ASVs selected by boolean mask m: circular mean,
    resultant length R, median lag with bootstrap CI and Wilcoxon P."""
    rng = numpy.random.default_rng(1)
    L = LAG[m]
    boot = numpy.array([numpy.median(rng.choice(L, len(L))) for _ in range(20000)])
    z = numpy.mean(numpy.exp(1j * DPSI[m]))
    return dict(
        n=int(m.sum()),
        asvs=[int(k + 1) for k in numpy.where(m)[0]],
        tau_rho2=float(stats.spearmanr(tau['DNA'][m], tau['RNA'][m]).correlation ** 2),
        amp_rho2=float(stats.spearmanr(amp['DNA'][m], amp['RNA'][m]).correlation ** 2),
        dpsi_mean=float(numpy.angle(z)),
        dpsi_R=float(numpy.abs(z)),
        lag_median=float(numpy.median(L)),
        lag_ci=[float(v) for v in numpy.percentile(boot, [2.5, 97.5])],
        lag_wilcoxon_p=float(stats.wilcoxon(L).pvalue),
        lag_sd=float(numpy.std(L, ddof=1)),
    )


out = {
    'all': summ(numpy.ones(n_asv, bool)),
    'annual_both': summ(annual),
    'significant_both': summ(robust),
    'annual_and_significant': summ(annual & robust),
}
json.dump(out, open(os.path.join(data_dir, 'revision_fig2_subsets.json'), 'w'), indent=1)
for k, v in out.items():
    print(
        '%-22s n=%2d  tau rho2 %.3f  amp rho2 %.3f  dpsi %.3f (R %.2f)  lag %+.1f d [%+.1f, %+.1f] P=%.2f  SD %.1f'
        % (
            k,
            v['n'],
            v['tau_rho2'],
            v['amp_rho2'],
            v['dpsi_mean'],
            v['dpsi_R'],
            v['lag_median'],
            *v['lag_ci'],
            v['lag_wilcoxon_p'],
            v['lag_sd'],
        )
    )
print('annual ASVs:', out['annual_both']['asvs'])
print('significant ASVs:', out['significant_both']['asvs'])
