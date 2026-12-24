"""
Revision analysis 14: added-variable (partial regression) summary of the r12 test, pooled over ASVs, for main Fig. 4d.

For each ASV, with eps_D, eps_R the residuals about the fitted oscillations and xi = eps_R - eps_D:
    y = residual of eps_D(t_{m+1}) after least-squares regression on [1, eps_D(t_m)]
    x = residual of xi(t_m)        after least-squares regression on [1, eps_D(t_m)]
Both are standardized within each ASV (so every ASV has equal weight) and pooled. The least-squares slope of y on x
within an ASV is proportional to the coefficient theta_2 tested in r12 (SI Eq. xi_predict).
Pooled points are binned into deciles of x; the summary is the mean y in each bin, and the pooled slope.
  observed:     the data
  null:         the fitted shared-fluctuation null model (SI Eq. null_shared), N_sim simulations at the sampling dates
  alternative:  the coupled model of r13 (SI Eq. null_coupled) with nu = 0.1 (and 0.05), N_alt simulations
Output: data/revision_ratio_added_variable.json
Usage: python r14_ratio_added_variable.py [--pickle PATH] [--out PATH]   (run from scripts/revision/)
"""

import os, sys, json, pickle, argparse, numpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r12_ratio_information as r12
import r13_ratio_information_power as r13

NBIN = 10


def added_variable(eD, eR):
    """eD, eR (R, n) -> standardized x, y (R, n-1)."""
    xi = eR - eD
    X = numpy.stack([numpy.ones_like(eD[:, :-1]), eD[:, :-1]], -1)

    def resid(v):
        """Residuals of v after regressing on the covariates X (per replicate), standardized to unit SD."""
        b = numpy.linalg.solve(numpy.einsum('rmp,rmq->rpq', X, X), numpy.einsum('rmp,rm->rp', X, v)[..., None])[..., 0]
        r = v - numpy.einsum('rmp,rp->rm', X, b)
        return r / r.std(1, keepdims=True)

    return resid(xi[:, :-1]), resid(eD[:, 1:])


def binned(x, y):
    """x, y (R, N) pooled -> bin-center x (R, NBIN), mean y (R, NBIN), pooled slope (R,)."""
    o = numpy.argsort(x, 1)
    xs = numpy.take_along_axis(x, o, 1)
    ys = numpy.take_along_axis(y, o, 1)
    edges = numpy.linspace(0, x.shape[1], NBIN + 1).astype(int)
    bx = numpy.stack([xs[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    by = numpy.stack([ys[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    slope = numpy.sum(x * y, 1) / numpy.sum(x * x, 1)
    return bx, by, slope


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickle', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--nsim', type=int, default=1000)
    ap.add_argument('--nalt', type=int, default=500)
    a = ap.parse_args()
    if a.pickle is None or a.out is None:
        sys.path.insert(0, os.path.join(HERE, '..'))
        import config, sine_parameter_utils

        a.pickle = a.pickle or sine_parameter_utils.param_otu_mle_dict_path
        a.out = a.out or os.path.join(config.data_directory, 'revision_ratio_added_variable.json')
    P = pickle.load(open(a.pickle, 'rb'))
    nasv = len(P['otu_labels'])
    rng = numpy.random.default_rng(14)
    data, fits = [], []
    for k in range(nasv):
        t, yD, yR, muD, muR = r12.residuals(P, k)
        eD, eR = yD - muD, yR - muR
        eD0, eR0 = eD - eD.mean(), eR - eR.mean()
        data.append((t, eD0, eR0))
        fits.append(r12.fit_null(t, eD0, eR0).x)
    pars = [r12.unpack(q) for q in fits]

    xo, yo = zip(*[added_variable(eD[None], eR[None]) for t, eD, eR in data])
    obs_x = numpy.concatenate([v[0] for v in xo])
    obs_y = numpy.concatenate([v[0] for v in yo])
    bx, by, sl = binned(obs_x[None], obs_y[None])
    # standard error of each observed bin mean (points within a bin treated as independent)
    o = numpy.argsort(obs_x)
    edges = numpy.linspace(0, len(obs_x), NBIN + 1).astype(int)
    se = [float(obs_y[o][a_:b_].std(ddof=1) / numpy.sqrt(b_ - a_)) for a_, b_ in zip(edges[:-1], edges[1:])]
    out = dict(
        n_points=int(len(obs_x)),
        observed=dict(x=bx[0].tolist(), y=by[0].tolist(), se=se, slope=float(sl[0])),
        points=dict(x=obs_x.round(4).tolist(), y=obs_y.round(4).tolist()),
    )

    def summarise(xs, ys):
        bx_, by_, sl_ = binned(numpy.concatenate(xs, 1), numpy.concatenate(ys, 1))
        return dict(
            x=numpy.median(bx_, 0).tolist(),
            y_median=numpy.median(by_, 0).tolist(),
            y_lo=numpy.percentile(by_, 2.5, 0).tolist(),
            y_hi=numpy.percentile(by_, 97.5, 0).tolist(),
            slope_median=float(numpy.median(sl_)),
            slope_lo=float(numpy.percentile(sl_, 2.5)),
            slope_hi=float(numpy.percentile(sl_, 97.5)),
            slopes=sl_,
        )

    xs, ys = [], []
    for (t, eD, eR), q in zip(data, fits):
        L = numpy.linalg.cholesky(r12.covariance(q, t))
        n = len(t)
        Z = rng.standard_normal((a.nsim, 2 * n)) @ L.T
        x_, y_ = added_variable(Z[:, :n], Z[:, n:])
        xs.append(x_)
        ys.append(y_)
    null = summarise(xs, ys)
    null_slopes = null.pop('slopes')
    out['null'] = null
    out['P_slope_greater'] = float((1 + numpy.sum(null_slopes >= sl[0])) / (a.nsim + 1))

    out['alternative'] = {}
    for nu in (0.05, 0.1):
        kap = [r13.kappa_for_delta(p, nu) for p in pars]
        xs, ys = [], []
        for i, (t, eD, eR) in enumerate(data):
            sD, sR = r13.simulate_daily(pars[i], kap[i], t, a.nalt, rng)
            sD, sR = sD - sD.mean(1, keepdims=True), sR - sR.mean(1, keepdims=True)
            x_, y_ = added_variable(sD, sR)
            xs.append(x_)
            ys.append(y_)
        alt = summarise(xs, ys)
        alt.pop('slopes')
        out['alternative']['%.2f' % nu] = alt

    json.dump(out, open(a.out, 'w'))
    print(
        'observed pooled slope %.3f; null median %.3f [%.3f, %.3f], P(>=) %.3f; alternative nu=0.05 %.3f, nu=0.1 %.3f [%.3f, %.3f]'
        % (
            sl[0],
            null['slope_median'],
            null['slope_lo'],
            null['slope_hi'],
            out['P_slope_greater'],
            out['alternative']['0.05']['slope_median'],
            out['alternative']['0.10']['slope_median'],
            out['alternative']['0.10']['slope_lo'],
            out['alternative']['0.10']['slope_hi'],
        )
    )
