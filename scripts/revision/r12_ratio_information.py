"""
Revision analysis 12: does rRNA:rDNA carry information about future rDNA beyond rDNA itself?

Residuals of CLR abundance about the fitted sine, per ASV: e_D (rDNA), e_R (rRNA), xi = e_R - e_D.

Null model (no physiology; "two noisy readouts of one shared state"), fitted per ASV by exact Gaussian ML at the
sampling dates:
    e_D(t) = s(t)     + n_D(t)
    e_R(t) = c s(t)   + n_R(t)
s is an OU process (correlation time theta_s, variance v_s), n_D and n_R are independent OU processes with a shorter
correlation time theta_n (< theta_s) and variances v_D, v_R. In this model xi has no causal effect on anything.

Test 3 (prediction): per ASV, OLS of e_D(t_{j+1}) on [1, e_D(t_j), xi(t_j)]; statistic = t-value of the xi coefficient
(g). The activity reading of rRNA:rDNA predicts g > 0. The null distribution of g comes from simulating the fitted null
model at the observed dates (not from OLS standard errors, and not from shifting xi: because e_R is a second noisy
readout of s, xi helps to denoise e_D(t_j) and g is not centered on zero even without physiology).
Variants: (B) future rRNA, e_R(t_{j+1}) on [1, e_R(t_j), xi(t_j)]; (C) full CLR rDNA, y_D(t_{j+1}) on [1, y_D(t_j), phi(t_j)].
Pooled statistic: mean of the per-ASV t-values; per-ASV P from the per-ASV simulations.

Test 2 (is the ratio the best combination?): OLS slope b of e_R on e_D (the ratio assumes b = 1), and var(u)/var(xi),
where u is the OLS residual; the null model gives the expected b, which is below 1 because e_D is itself noisy.

Test 1 (does cancellation explain xi?): the null model's implied correlation time and variance of xi, compared with the
OU fit to xi itself (revision_ou_residuals.json, dtype 'XI').

Output: data/revision_ratio_information.json and data/revision_ratio_information_null.npz (simulated t-values, 21 x nsim)
Usage: python r12_ratio_information.py [--pickle PATH] [--out PATH] [--nsim 1000]   (run from scripts/revision/)
"""

import os, sys, json, pickle, argparse, numpy
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))


def residuals(P, k):
    """Days, observed CLR abundances and fitted oscillating means of rDNA and rRNA for ASV index k, sorted by day."""
    t = numpy.asarray(P['data']['days']['DNA'][k], float)
    y, mu = {}, {}
    for dt in ['DNA', 'RNA']:
        y[dt] = numpy.asarray(P['data']['clr_afd'][dt][k], float)
        mu[dt] = numpy.log(P['param_mean_mle'][dt][k]) + P['amp_mle'][dt][k] * numpy.sin(
            P['freq_mle'][dt][k] * t + P['phase_mle'][dt][k]
        )
    o = numpy.argsort(t)
    return t[o], y['DNA'][o], y['RNA'][o], mu['DNA'][o], mu['RNA'][o]


def unpack(q):
    """Map the unconstrained optimization vector q to the null-model parameters (shared and noise correlation times,
    variances, rRNA loading)."""
    th_s = numpy.exp(q[0])
    th_n = th_s / (1 + numpy.exp(-q[1]))
    return th_s, th_n, numpy.exp(q[2]), numpy.exp(q[3]), numpy.exp(q[4]), q[5]


def covariance(q, t):
    """Joint covariance matrix of the rDNA and rRNA residuals at days t under the shared-state null model."""
    th_s, th_n, vs, vD, vR, c = unpack(q)
    lag = numpy.abs(t[:, None] - t[None, :])
    rs = numpy.exp(-lag / th_s)
    rn = numpy.exp(-lag / th_n)
    n = len(t)
    C = numpy.empty((2 * n, 2 * n))
    C[:n, :n] = vs * rs + vD * rn
    C[n:, n:] = c * c * vs * rs + vR * rn
    C[:n, n:] = c * vs * rs
    C[n:, :n] = C[:n, n:].T
    return C


def nll(q, t, Y):
    """Gaussian negative log-likelihood of the stacked residuals Y under the null model with parameters q."""
    try:
        cf = cho_factor(covariance(q, t), lower=True)
    except numpy.linalg.LinAlgError:
        return 1e10
    return 0.5 * (2 * numpy.sum(numpy.log(numpy.diag(cf[0]))) + Y @ cho_solve(cf, Y) + len(Y) * numpy.log(2 * numpy.pi))


def fit_null(t, eD, eR):
    """Fit the shared-state null model to one ASV's rDNA and rRNA residuals by maximum likelihood (several starting
    values)."""
    Y = numpy.concatenate([eD, eR])
    cv = numpy.cov(eD, eR)
    vs0 = max(cv[0, 1], 0.2 * cv[0, 0])
    best = None
    for th in (8.0, 15.0, 30.0, 60.0):
        for f in (-1.5, 0.0):
            q0 = [
                numpy.log(th),
                f,
                numpy.log(vs0),
                numpy.log(max(cv[0, 0] - vs0, 0.05 * cv[0, 0])),
                numpy.log(max(cv[1, 1] - vs0, 0.05 * cv[1, 1])),
                1.0,
            ]
            r = minimize(
                nll,
                q0,
                args=(t, Y),
                method='L-BFGS-B',
                bounds=[(numpy.log(1.0), numpy.log(500.0)), (-8, 8), (-12, 3), (-12, 3), (-12, 3), (-3, 3)],
            )
            if best is None or r.fun < best.fun:
                best = r
    return best


def tstat(target, X):
    """Batched OLS t-value of the last column. target (R, m), X (R, m, p)."""
    XtX = numpy.einsum('rmp,rmq->rpq', X, X)
    Xty = numpy.einsum('rmp,rm->rp', X, target)
    beta = numpy.linalg.solve(XtX, Xty[..., None])[..., 0]
    res = target - numpy.einsum('rmp,rp->rm', X, beta)
    s2 = numpy.sum(res**2, 1) / (X.shape[1] - X.shape[2])
    se = numpy.sqrt(s2 * numpy.linalg.inv(XtX)[:, -1, -1])
    return beta[:, -1], beta[:, -1] / se


def stats(eD, eR, muD, muR):
    """eD, eR: (R, n). Returns dict of per-replicate statistics."""
    xi = eR - eD
    one = numpy.ones_like(eD[:, :-1])
    out = {}
    out['gA'], out['tA'] = tstat(eD[:, 1:], numpy.stack([one, eD[:, :-1], xi[:, :-1]], -1))
    out['gB'], out['tB'] = tstat(eR[:, 1:], numpy.stack([one, eR[:, :-1], xi[:, :-1]], -1))
    yD = muD + eD
    phi = (muR + eR) - yD
    out['gC'], out['tC'] = tstat(yD[:, 1:], numpy.stack([one, yD[:, :-1], phi[:, :-1]], -1))
    d = eD - eD.mean(1, keepdims=True)
    r = eR - eR.mean(1, keepdims=True)
    out['b'] = numpy.sum(d * r, 1) / numpy.sum(d * d, 1)
    u = r - out['b'][:, None] * d
    x = xi - xi.mean(1, keepdims=True)
    out['var_u_over_var_xi'] = numpy.sum(u * u, 1) / numpy.sum(x * x, 1)
    out['acf1_xi'] = numpy.sum(x[:, 1:] * x[:, :-1], 1) / numpy.sum(x * x, 1)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickle', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ou', default=None)
    ap.add_argument('--nsim', type=int, default=1000)
    a = ap.parse_args()
    if a.pickle is None or a.out is None:
        sys.path.insert(0, os.path.join(HERE, '..'))
        import config, sine_parameter_utils

        a.pickle = a.pickle or sine_parameter_utils.param_otu_mle_dict_path
        a.out = a.out or os.path.join(config.data_directory, 'revision_ratio_information.json')
        a.ou = a.ou or os.path.join(config.data_directory, 'revision_ou_residuals.json')
    P = pickle.load(open(a.pickle, 'rb'))
    rng = numpy.random.default_rng(12)
    ou_xi = {}
    if a.ou and os.path.exists(a.ou):
        ou_xi = {d['asv']: d for d in json.load(open(a.ou)) if d['dtype'] == 'XI'}
    per, keys = [], ['tA', 'tB', 'tC']
    sims = {k: [] for k in keys}
    for k in range(len(P['otu_labels'])):
        t, yD, yR, muD, muR = residuals(P, k)
        eD, eR = yD - muD, yR - muR
        mD, mR = eD.mean(), eR.mean()
        eD0, eR0 = eD - mD, eR - mR
        fit = fit_null(t, eD0, eR0)
        th_s, th_n, vs, vD, vR, c = unpack(fit.x)
        # independent-noise-only model (no shared state) for comparison: is the shared component needed?
        obs = {kk: float(v[0]) for kk, v in stats(eD[None], eR[None], muD[None], muR[None]).items()}
        L = numpy.linalg.cholesky(covariance(fit.x, t))
        n = len(t)
        Z = rng.standard_normal((a.nsim, 2 * n)) @ L.T
        sD, sR = Z[:, :n] + mD, Z[:, n:] + mR
        sim = stats(sD, sR, muD[None], muR[None])
        row = dict(
            asv=k + 1,
            theta_s=float(th_s),
            theta_n=float(th_n),
            v_s=float(vs),
            v_D=float(vD),
            v_R=float(vR),
            c=float(c),
            shared_frac_D=float(vs / (vs + vD)),
            shared_frac_R=float(c * c * vs / (c * c * vs + vR)),
            xi_var_model=float((c - 1) ** 2 * vs + vD + vR),
            xi_var_obs=float(numpy.var(eR - eD, ddof=1)),
            theta_xi_ou=float(ou_xi[k + 1]['theta_d']) if k + 1 in ou_xi else None,
            nll=float(fit.fun),
        )
        for kk, v in obs.items():
            row[kk + '_obs'] = v
            row[kk + '_null_median'] = float(numpy.median(sim[kk]))
            row[kk + '_null_lo'], row[kk + '_null_hi'] = [float(x) for x in numpy.percentile(sim[kk], [2.5, 97.5])]
        for kk in keys:
            row['P_' + kk + '_greater'] = float((1 + numpy.sum(sim[kk] >= obs[kk])) / (a.nsim + 1))
            row['P_' + kk + '_two'] = float(
                min(1, 2 * min((1 + numpy.sum(sim[kk] >= obs[kk])), (1 + numpy.sum(sim[kk] <= obs[kk]))) / (a.nsim + 1))
            )
            sims[kk].append(sim[kk])
        per.append(row)
        print(
            'ASV %2d  th_s %5.1f th_n %4.1f c %.2f shared D %.2f R %.2f | tA %+.2f (null %+.2f) P>=%.3f | b %.2f (null %.2f)'
            % (
                k + 1,
                th_s,
                th_n,
                c,
                row['shared_frac_D'],
                row['shared_frac_R'],
                obs['tA'],
                row['tA_null_median'],
                row['P_tA_greater'],
                obs['b'],
                row['b_null_median'],
            ),
            flush=True,
        )
    pooled = {}
    for kk in keys:
        o = numpy.mean([r[kk + '_obs'] for r in per])
        s = numpy.mean(numpy.array(sims[kk]), 0)
        pooled[kk] = dict(
            obs_mean_t=float(o),
            null_median=float(numpy.median(s)),
            null_lo=float(numpy.percentile(s, 2.5)),
            null_hi=float(numpy.percentile(s, 97.5)),
            P_greater=float((1 + numpy.sum(s >= o)) / (a.nsim + 1)),
            P_two=float(min(1, 2 * min(1 + numpy.sum(s >= o), 1 + numpy.sum(s <= o)) / (a.nsim + 1))),
        )
    json.dump(dict(per_asv=per, pooled=pooled, nsim=a.nsim), open(a.out, 'w'), indent=1)
    numpy.savez_compressed(a.out.replace('.json', '_null.npz'), **{kk: numpy.array(sims[kk]) for kk in keys})
    print('\npooled (mean t over 21 ASVs):')
    for kk, d in pooled.items():
        print(
            '  %s: obs %+.2f, null median %+.2f [%+.2f, %+.2f], P(>=) %.3f, P(two) %.3f'
            % (kk, d['obs_mean_t'], d['null_median'], d['null_lo'], d['null_hi'], d['P_greater'], d['P_two'])
        )
    f = lambda key: numpy.array([r[key] for r in per], float)
    print(
        'theta_s median %.1f d, theta_n median %.1f d, c median %.2f, shared fraction rDNA %.2f rRNA %.2f'
        % (
            numpy.median(f('theta_s')),
            numpy.median(f('theta_n')),
            numpy.median(f('c')),
            numpy.median(f('shared_frac_D')),
            numpy.median(f('shared_frac_R')),
        )
    )
    print(
        'b obs median %.2f vs null median %.2f; var(u)/var(xi) obs median %.2f'
        % (numpy.median(f('b_obs')), numpy.median(f('b_null_median')), numpy.median(f('var_u_over_var_xi_obs')))
    )
    print(
        'xi variance obs/model median %.2f; xi acf1 obs median %.2f vs null %.2f'
        % (
            numpy.median(f('xi_var_obs') / f('xi_var_model')),
            numpy.median(f('acf1_xi_obs')),
            numpy.median(f('acf1_xi_null_median')),
        )
    )
    print(
        'per-ASV tA P(>=)<0.05: %d/21; P(two)<0.05: %d/21'
        % (numpy.sum(f('P_tA_greater') < 0.05), numpy.sum(f('P_tA_two') < 0.05))
    )
