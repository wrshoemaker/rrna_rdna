"""
Revision analysis 8: correlation time of the fluctuations about the fitted oscillations, per series.
For each of the 42 series (21 ASVs x rDNA/rRNA), the residuals of the CLR-transformed abundance about the fitted sine
(joint-MLE fits) are fitted with an Ornstein-Uhlenbeck process by exact maximum likelihood at the sampling dates
(irregular spacing). theta is profiled on a log grid (0.5-300 d); 95% interval from the profile (drop of 1.92).
Also reports the likelihood ratio against independent (white) fluctuations and the lag-1..3 sample autocorrelations.
The same fit is applied, per ASV, to xi = residual(rRNA) - residual(rDNA), the fluctuations left in rRNA:rDNA once the
shared component cancels (dtype 'XI').
Output: data/revision_ou_residuals.json (list of dicts with asv, dtype, theta_d, theta_lo, theta_hi, lr_white, acf1-3)
Usage: python r8_ou_residuals.py   (run from scripts/revision/)
"""

import os, sys, json, pickle, numpy
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config, sine_parameter_utils


def ou_nll(theta, t, r):
    """Fit mean and variance of an Ornstein-Uhlenbeck process with correlation time theta to residuals r at days t;
    returns the optimization result."""
    dt = numpy.diff(t)
    a = numpy.exp(-dt / theta)

    def nll(p):
        """Exact negative log-likelihood of the OU process for mean and log variance p."""
        mu, lv = p
        v = numpy.exp(lv)
        e = r - mu
        q = e[1:] - a * e[:-1]
        vv = v * (1 - a**2)
        return 0.5 * (numpy.log(2 * numpy.pi * v) + e[0] ** 2 / v) + 0.5 * numpy.sum(
            numpy.log(2 * numpy.pi * vv) + q**2 / vv
        )

    return minimize(
        nll,
        [r.mean(), numpy.log(r.var())],
        method='Nelder-Mead',
        options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 2000},
    ).fun


if __name__ == '__main__':
    P = pickle.load(open(sine_parameter_utils.param_otu_mle_dict_path, 'rb'))
    grid = numpy.exp(numpy.linspace(numpy.log(0.5), numpy.log(300), 120))
    out = []
    for dt in ['DNA', 'RNA']:
        for k in range(len(P['otu_labels'])):
            t = numpy.asarray(P['data']['days'][dt][k], float)
            o = numpy.argsort(t)
            t = t[o]
            y = numpy.asarray(P['data']['clr_afd'][dt][k], float)[o]
            r = (
                y
                - numpy.log(P['param_mean_mle'][dt][k])
                - P['amp_mle'][dt][k] * numpy.sin(P['freq_mle'][dt][k] * t + P['phase_mle'][dt][k])
            )
            nl = numpy.array([ou_nll(th, t, r) for th in grid])
            i = nl.argmin()
            ci = grid[nl <= nl[i] + 1.92]
            white = 0.5 * len(r) * (numpy.log(2 * numpy.pi * r.var()) + 1)
            rc = r - r.mean()
            acf = [float(numpy.sum(rc[L:] * rc[:-L]) / numpy.sum(rc * rc)) for L in (1, 2, 3)]
            out.append(
                dict(
                    asv=k + 1,
                    dtype=dt,
                    theta_d=float(grid[i]),
                    theta_lo=float(ci.min()),
                    theta_hi=float(ci.max()),
                    lr_white=float(2 * (white - nl[i])),
                    acf1=acf[0],
                    acf2=acf[1],
                    acf3=acf[2],
                )
            )
    for k in range(len(P['otu_labels'])):
        res = {}
        for dt in ['DNA', 'RNA']:
            t = numpy.asarray(P['data']['days'][dt][k], float)
            y = numpy.asarray(P['data']['clr_afd'][dt][k], float)
            res[dt] = (
                y
                - numpy.log(P['param_mean_mle'][dt][k])
                - P['amp_mle'][dt][k] * numpy.sin(P['freq_mle'][dt][k] * t + P['phase_mle'][dt][k])
            )
        o = numpy.argsort(t)
        t = t[o]
        r = (res['RNA'] - res['DNA'])[o]
        nl = numpy.array([ou_nll(th, t, r) for th in grid])
        i = nl.argmin()
        ci = grid[nl <= nl[i] + 1.92]
        white = 0.5 * len(r) * (numpy.log(2 * numpy.pi * r.var()) + 1)
        rc = r - r.mean()
        acf = [float(numpy.sum(rc[L:] * rc[:-L]) / numpy.sum(rc * rc)) for L in (1, 2, 3)]
        out.append(
            dict(
                asv=k + 1,
                dtype='XI',
                theta_d=float(grid[i]),
                theta_lo=float(ci.min()),
                theta_hi=float(ci.max()),
                lr_white=float(2 * (white - nl[i])),
                acf1=acf[0],
                acf2=acf[1],
                acf3=acf[2],
            )
        )
    json.dump(out, open(os.path.join(config.data_directory, 'revision_ou_residuals.json'), 'w'), indent=1)
    th = numpy.array([d['theta_d'] for d in out if d['dtype'] != 'XI'])
    tx = numpy.array([d['theta_d'] for d in out if d['dtype'] == 'XI'])
    print(
        'xi: theta median %.1f IQR %.1f-%.1f range %.1f-%.1f'
        % (numpy.median(tx), *numpy.percentile(tx, [25, 75]), tx.min(), tx.max())
    )
    print(
        'theta median %.1f IQR %.1f-%.1f range %.1f-%.1f; LR>3.84 %d/42'
        % (
            numpy.median(th),
            *numpy.percentile(th, [25, 75]),
            th.min(),
            th.max(),
            sum(d['lr_white'] > 3.84 for d in out if d['dtype'] != 'XI'),
        )
    )
