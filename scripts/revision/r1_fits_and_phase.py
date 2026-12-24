"""
Revision analysis 1 (Reviewer C-1, A-O2): corrected sine fits and the rRNA-rDNA
phase difference, using circular statistics.

Usage: python r1_fits_and_phase.py [old_pickle]
"""

import os, sys, pickle, numpy
from scipy import stats

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')
fits = pickle.load(open(os.path.join(DATA, 'param_otu_mle_dict.pickle'), 'rb'))
fits_other = pickle.load(open(sys.argv[1], 'rb')) if len(sys.argv) > 1 else None

fam = {}
for line in open(os.path.join(DATA, 'dada2', 'DNA', 'taxa_DNA.txt')).read().splitlines()[1:]:
    f = line.replace('"', '').split('\t')
    fam[f[0]] = f[5] if len(f) > 5 and f[5] != 'NA' else '?'
labels = fits['otu_labels']
n = len(labels)
g = lambda d, key, t: numpy.asarray(d['%s_mle' % key][t]) if key != 'lrt' else numpy.asarray(d['lrt_pvalue'][t])
tau = {t: 2 * numpy.pi / g(fits, 'freq', t) for t in ['DNA', 'RNA']}
amp = {t: g(fits, 'amp', t) for t in ['DNA', 'RNA']}
phs = {t: g(fits, 'phase', t) for t in ['DNA', 'RNA']}
lrt = {t: g(fits, 'lrt', t) for t in ['DNA', 'RNA']}


def circ_summary(x):
    """Circular mean direction, mean resultant length R and Rayleigh-test P of angles x."""
    C, S = numpy.mean(numpy.cos(x)), numpy.mean(numpy.sin(x))
    R = numpy.hypot(C, S)
    mu = numpy.arctan2(S, C)
    m = len(x)
    Z = m * R**2
    p_rayleigh = numpy.exp(numpy.sqrt(1 + 4 * m + 4 * (m**2 - (m * R) ** 2)) - (1 + 2 * m))  # Zar 27.4
    return mu, R, p_rayleigh


def v_test(x, mu0=0.0):
    """V-test for clustering of angles x around direction mu0; returns (u statistic, one-sided P)."""
    m = len(x)
    C, S = numpy.mean(numpy.cos(x)), numpy.mean(numpy.sin(x))
    R = numpy.hypot(C, S)
    mu = numpy.arctan2(S, C)
    V = m * R * numpy.cos(mu - mu0)
    u = V * numpy.sqrt(2.0 / m)
    return u, 1 - stats.norm.cdf(u)


def boot_ci_mean_dir(x, n_boot=10000, seed=1):
    """Bootstrap 95% interval of the circular mean direction of x."""
    rng = numpy.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        s = rng.choice(x, len(x), replace=True)
        out.append(numpy.arctan2(numpy.mean(numpy.sin(s)), numpy.mean(numpy.cos(s))))
    out = numpy.unwrap(numpy.sort(numpy.asarray(out)))
    mu = numpy.arctan2(numpy.mean(numpy.sin(x)), numpy.mean(numpy.cos(x)))
    d = numpy.angle(numpy.exp(1j * (numpy.asarray(out) - mu)))
    lo, hi = numpy.percentile(d, [2.5, 97.5])
    return mu + lo, mu + hi


print('=== Corrected fits (%s) ===' % fits.get('settings'))
print(
    '%-4s %-18s %7s %7s %6s %6s %8s %8s %6s'
    % ('ASV', 'family', 'tauD', 'tauR', 'AmpD', 'AmpR', 'lrtP_D', 'lrtP_R', 'dpsi')
)
dpsi = numpy.angle(numpy.exp(1j * (phs['RNA'] - phs['DNA'])))
for k in range(n):
    print(
        '%-4d %-18s %7.0f %7.0f %6.2f %6.2f %8.4f %8.4f %+6.2f'
        % (
            k + 1,
            fam.get(labels[k], '?')[:18],
            tau['DNA'][k],
            tau['RNA'][k],
            amp['DNA'][k],
            amp['RNA'][k],
            lrt['DNA'][k],
            lrt['RNA'][k],
            dpsi[k],
        )
    )

print(
    '\nLRT significant at 0.05 (1000 bootstraps): rDNA %d/%d, rRNA %d/%d'
    % ((lrt['DNA'] < 0.05).sum(), n, (lrt['RNA'] < 0.05).sum(), n)
)
r, p = stats.spearmanr(tau['DNA'], tau['RNA'])
print('tau rDNA vs rRNA: Spearman rho = %.2f, P = %.3g' % (r, p))
r, p = stats.spearmanr(amp['DNA'], amp['RNA'])
print('amp rDNA vs rRNA: Spearman rho = %.2f, P = %.3g' % (r, p))
print(
    'tau within 15%% of 365 d: rDNA %d, rRNA %d; tau > 450 d: rDNA %d, rRNA %d'
    % (
        (abs(tau['DNA'] - 365) < 55).sum(),
        (abs(tau['RNA'] - 365) < 55).sum(),
        (tau['DNA'] > 450).sum(),
        (tau['RNA'] > 450).sum(),
    )
)

if fits_other is not None:
    to = {t: 2 * numpy.pi / g(fits_other, 'freq', t) for t in ['DNA', 'RNA']}
    dpo = numpy.angle(numpy.exp(1j * (g(fits_other, 'phase', 'RNA') - g(fits_other, 'phase', 'DNA'))))
    mu, R, pr = circ_summary(dpo)
    print('\nOLD (mislabeled) delta-psi: circular mean %.2f rad, R = %.3f, Rayleigh P = %.3g' % (mu, R, pr))

print('\n=== Phase difference, delta-psi = psi_rRNA - psi_rDNA (positive = rRNA peaks earlier) ===')
mu, R, pr = circ_summary(dpsi)
lo, hi = boot_ci_mean_dir(dpsi)
u, pv = v_test(dpsi, 0.0)
print(
    'All %d ASVs: circular mean %.2f rad (95%% bootstrap CI %.2f to %.2f), R = %.3f, Rayleigh P = %.3g, V-test toward 0: u = %.2f, P = %.3g'
    % (n, mu, lo, hi, R, pr, u, pv)
)
match = numpy.abs(tau['RNA'] - tau['DNA']) / ((tau['RNA'] + tau['DNA']) / 2) < 0.15
x = dpsi[match]
mu, R, pr = circ_summary(x)
lo, hi = boot_ci_mean_dir(x)
lag_days = x * ((tau['RNA'][match] + tau['DNA'][match]) / 2) / (2 * numpy.pi)
print(
    'Matched periods (|tauR - tauD| < 15%%, n = %d): circular mean %.2f rad (CI %.2f to %.2f), R = %.3f, Rayleigh P = %.3g'
    % (match.sum(), mu, lo, hi, R, pr)
)
print(
    '   implied rRNA lead (days): median %+.1f, IQR %+.1f to %+.1f; positive for %d/%d'
    % (numpy.median(lag_days), *numpy.percentile(lag_days, [25, 75]), (lag_days > 0).sum(), len(lag_days))
)
w = stats.wilcoxon(lag_days)
print('   Wilcoxon signed-rank on lead in days: P = %.3g' % w.pvalue)
