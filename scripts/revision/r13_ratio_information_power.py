"""
Revision analysis 13: power of the r12 test, and longer prediction horizons.

(1) Horizons. For k = 1..4 samples ahead, per ASV OLS of eps_D(t_{m+k}) on [1, eps_D(t_m), xi(t_m)]; statistic T_i^(k)
    = t-value of the xi coefficient; pooled Tbar^(k) = mean over ASVs. Null: the fitted shared-OU null model of r12
    (SI Eq. null_shared), N_sim simulations at the sampling dates; one-sided P (activity predicts > 0).

(2) Power. Alternative model on a daily grid: rRNA-specific fluctuations feed the shared component,
        chi(d+1)    = a_chi chi(d) + kappa zeta_R(d) + w_chi(d)
        zeta_R(d+1) = a_zeta zeta_R(d) + w_R(d),   zeta_D likewise,
        eps_D = chi + zeta_D,   eps_R = h chi + zeta_R,
    with a = exp(-1 d / tau), the null-model parameters fitted to each ASV, and var(w_chi) reduced so that the
    stationary variance of chi stays v_chi (so the alternative matches the data's variances). Effect size, the same
    for every ASV:
        delta = E[eps_D(t + 7 d) | zeta_R(t) = 1 SD] / SD(eps_D),
    the rise of rDNA a week after a one-standard-deviation rRNA-specific excess, in units of the SD of the rDNA
    fluctuations. kappa is solved per ASV to give each delta. Series are read off at the observed sampling days.
    (a) fixed null: power = fraction of replicates whose Tbar exceeds the 95th percentile of the null Tbar from the
        data-fitted null (N_rep replicates per delta);
    (b) refit null (the full procedure): for each replicate the null model is refitted to the simulated series and
        simulated N_sim_refit times; power = fraction with one-sided P < 0.05 (N_rep_refit replicates per delta).
    kappa = 0 gives the size of the test.
(3) Horizons with an approximate refit of the oscillation: observed and simulated residuals are both projected off
    [1, sin(omega t), cos(omega t)] at each series' fitted frequency, so the simulations lose the low-frequency
    variance that fitting the sine removes from the data ('horizons_projected').

Output: data/revision_ratio_information_power.json
Usage: python r13_ratio_information_power.py [--pickle PATH] [--out PATH] [--part horizons|fixed|refit|all]
       (run from scripts/revision/; imports r12_ratio_information)
"""

import os, sys, json, pickle, argparse, time, numpy
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r12_ratio_information as r12

DELTAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
DELTAS_REFIT = [0.0, 0.1, 0.2, 0.3]


def horizon_stats(eD, eR, K=4):
    """eD, eR (R, n). Returns (K, R) t-values for horizons 1..K."""
    xi = eR - eD
    out = []
    for k in range(1, K + 1):
        one = numpy.ones_like(eD[:, :-k])
        out.append(r12.tstat(eD[:, k:], numpy.stack([one, eD[:, :-k], xi[:, :-k]], -1))[1])
    return numpy.array(out)


def project(x, t, w):
    """Remove from x its projection onto a constant and a sinusoid of angular frequency w (mimics refitting the
    oscillation)."""
    X = numpy.stack([numpy.ones_like(t), numpy.sin(w * t), numpy.cos(w * t)], 1)
    return x - x @ (X @ numpy.linalg.pinv(X)).T


def daily_system(p, kappa):
    """State-space matrices (transition A, noise covariance Q, stationary covariance P0) of the coupled model on a
    daily grid for coupling kappa."""
    th_s, th_n, vs, vD, vR, h = p
    ac, az = numpy.exp(-1 / th_s), numpy.exp(-1 / th_n)
    A = numpy.array([[ac, kappa, 0], [0, az, 0], [0, 0, az]])
    qR, qD = vR * (1 - az**2), vD * (1 - az**2)
    # part of var(chi) driven by zeta_R through kappa
    Pk = solve_discrete_lyapunov(A, numpy.diag([0.0, qR, qD]))
    qc = (vs - Pk[0, 0]) * (1 - ac**2)
    if qc <= 0:
        return None
    Q = numpy.diag([qc, qR, qD])
    P0 = solve_discrete_lyapunov(A, Q)
    return A, Q, P0


def delta_of_kappa(p, kappa, days=7):
    """Effect size: rise of rDNA one week after a one-SD rRNA-specific excess, in SD units of the rDNA fluctuations,
    for coupling kappa."""
    th_s, th_n, vs, vD, vR, h = p
    sysm = daily_system(p, kappa)
    if sysm is None:
        return numpy.inf
    A = sysm[0]
    x = numpy.array([0.0, numpy.sqrt(vR), 0.0])
    for _ in range(days):
        x = A @ x
    return x[0] / numpy.sqrt(vs + vD)


def kappa_for_delta(p, delta):
    """Coupling kappa that gives effect size delta (root finding)."""
    if delta == 0:
        return 0.0
    hi = 1e-3
    while delta_of_kappa(p, hi) < delta:
        hi *= 2
        if hi > 50:
            return None
    return brentq(lambda k: delta_of_kappa(p, k) - delta, 0, hi, xtol=1e-10)


def simulate_daily(p, kappa, days, R, rng):
    """Simulate R replicates of (eps_D, eps_R) at integer sampling days."""
    th_s, th_n, vs, vD, vR, h = p
    A, Q, P0 = daily_system(p, kappa)
    L0 = numpy.linalg.cholesky(P0 + 1e-15 * numpy.eye(3))
    sq = numpy.sqrt(numpy.diag(Q))
    x = rng.standard_normal((R, 3)) @ L0.T
    d0, d1 = int(days.min()), int(days.max())
    keep = {int(d): j for j, d in enumerate(days)}
    out = numpy.empty((R, len(days), 3))
    for d in range(d0, d1 + 1):
        if d in keep:
            out[:, keep[d]] = x
        x = x @ A.T + rng.standard_normal((R, 3)) * sq
    chi, zR, zD = out[..., 0], out[..., 1], out[..., 2]
    return chi + zD, h * chi + zR


def fit_from(t, eD, eR, q_start):
    """Refit the null model to simulated residuals starting from q_start."""
    Y = numpy.concatenate([eD, eR])
    r = minimize(
        r12.nll,
        q_start,
        args=(t, Y),
        method='L-BFGS-B',
        bounds=[(numpy.log(1.0), numpy.log(500.0)), (-8, 8), (-12, 3), (-12, 3), (-12, 3), (-3, 3)],
    )
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickle', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--part', default='all')
    ap.add_argument('--nsim', type=int, default=1000)
    ap.add_argument('--nrep', type=int, default=500)
    ap.add_argument('--nrep_refit', type=int, default=100)
    ap.add_argument('--nsim_refit', type=int, default=200)
    ap.add_argument('--deltas_refit', default=None, help='comma-separated subset of deltas for the refit part')
    a = ap.parse_args()
    if a.pickle is None or a.out is None:
        sys.path.insert(0, os.path.join(HERE, '..'))
        import config, sine_parameter_utils

        a.pickle = a.pickle or sine_parameter_utils.param_otu_mle_dict_path
        a.out = a.out or os.path.join(config.data_directory, 'revision_ratio_information_power.json')
    P = pickle.load(open(a.pickle, 'rb'))
    nasv = len(P['otu_labels'])
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}

    # fit the null model to every ASV (same as r12)
    data, fits = [], []
    for k in range(nasv):
        t, yD, yR, muD, muR = r12.residuals(P, k)
        eD, eR = yD - muD, yR - muR
        eD0, eR0 = eD - eD.mean(), eR - eR.mean()
        f = r12.fit_null(t, eD0, eR0)
        data.append((t, eD0, eR0))
        fits.append(f.x)
    pars = [r12.unpack(q) for q in fits]

    if a.part in ('horizons', 'all'):
        for variant in ('horizons', 'horizons_projected'):
            rng = numpy.random.default_rng(13)
            obs, null = [], []
            for k, ((t, eD, eR), q) in enumerate(zip(data, fits)):
                L = numpy.linalg.cholesky(r12.covariance(q, t))
                n = len(t)
                Z = rng.standard_normal((a.nsim, 2 * n)) @ L.T
                zD, zR = Z[:, :n], Z[:, n:]
                if variant == 'horizons_projected':
                    wD, wR = P['freq_mle']['DNA'][k], P['freq_mle']['RNA'][k]
                    eD, eR, zD, zR = project(eD, t, wD), project(eR, t, wR), project(zD, t, wD), project(zR, t, wR)
                obs.append(horizon_stats(eD[None], eR[None])[:, 0])
                null.append(horizon_stats(zD, zR))
            obs, null = numpy.array(obs), numpy.array(null)  # (nasv, K), (nasv, K, nsim)
            H = []
            for k in range(obs.shape[1]):
                o = obs[:, k].mean()
                s_ = null[:, k, :].mean(0)
                pa = [float((1 + numpy.sum(null[i, k] >= obs[i, k])) / (a.nsim + 1)) for i in range(nasv)]
                pl = [float((1 + numpy.sum(null[i, k] <= obs[i, k])) / (a.nsim + 1)) for i in range(nasv)]
                H.append(
                    dict(
                        horizon_samples=k + 1,
                        obs_mean_t=float(o),
                        null_median=float(numpy.median(s_)),
                        null_lo=float(numpy.percentile(s_, 2.5)),
                        null_hi=float(numpy.percentile(s_, 97.5)),
                        P_greater=float((1 + numpy.sum(s_ >= o)) / (a.nsim + 1)),
                        P_less=float((1 + numpy.sum(s_ <= o)) / (a.nsim + 1)),
                        n_asv_P_greater_lt_005=int(sum(p < 0.05 for p in pa)),
                        n_asv_P_less_lt_005=int(sum(p < 0.05 for p in pl)),
                    )
                )
                print(
                    '%s %d: Tbar %+.2f, null median %+.2f [%+.2f, %+.2f], P(>=) %.3f, P(<=) %.3f; ASVs P(>=)<0.05: %d, P(<=)<0.05: %d'
                    % (
                        variant,
                        k + 1,
                        o,
                        H[-1]['null_median'],
                        H[-1]['null_lo'],
                        H[-1]['null_hi'],
                        H[-1]['P_greater'],
                        H[-1]['P_less'],
                        H[-1]['n_asv_P_greater_lt_005'],
                        H[-1]['n_asv_P_less_lt_005'],
                    ),
                    flush=True,
                )
            res[variant] = H
            if variant == 'horizons':
                res['null_Tbar_h1'] = null[:, 0, :].mean(0).tolist()
        json.dump(res, open(a.out, 'w'), indent=1)

    if a.part in ('fixed', 'all'):
        rng = numpy.random.default_rng(1313)
        crit = numpy.percentile(res['null_Tbar_h1'], 95)
        F = []
        for delta in DELTAS:
            kap = [kappa_for_delta(p, delta) for p in pars]
            ok = [i for i in range(nasv) if kap[i] is not None]
            T = numpy.zeros(a.nrep)
            for i in ok:
                t = data[i][0]
                sD, sR = simulate_daily(pars[i], kap[i], t, a.nrep, rng)
                T += r12.tstat(
                    sD[:, 1:], numpy.stack([numpy.ones_like(sD[:, :-1]), sD[:, :-1], (sR - sD)[:, :-1]], -1)
                )[1]
            T /= len(ok)
            # share of var(eps_D) driven by rRNA-specific fluctuations under this coupling
            share = []
            for i in ok:
                th_s, th_n, vs, vD, vR, h = pars[i]
                Ak = daily_system(pars[i], kap[i])[0]
                Pk = solve_discrete_lyapunov(Ak, numpy.diag([0.0, vR * (1 - numpy.exp(-2 / th_n)), 0.0]))
                share.append(Pk[0, 0] / (vs + vD))
            F.append(
                dict(
                    delta=delta,
                    n_asv=len(ok),
                    power=float(numpy.mean(T > crit)),
                    Tbar_median=float(numpy.median(T)),
                    share_var_rDNA_from_rRNA_median=float(numpy.median(share)),
                )
            )
            print(
                'fixed null: delta %.2f (%d ASVs): power %.3f, Tbar median %+.2f; median share of rDNA variance driven by rRNA-specific fluctuations %.3f'
                % (delta, len(ok), F[-1]['power'], F[-1]['Tbar_median'], F[-1]['share_var_rDNA_from_rRNA_median']),
                flush=True,
            )
        res['power_fixed_null'] = dict(critical_Tbar=float(crit), rows=F)
        json.dump(res, open(a.out, 'w'), indent=1)

    if a.part in ('refit', 'all'):
        rng = numpy.random.default_rng(131313)
        G = res.get('power_refit_null', {}).get('rows', [])
        done = {r['delta'] for r in G}
        for delta in [float(x) for x in a.deltas_refit.split(',')] if a.deltas_refit else DELTAS_REFIT:
            if delta in done:
                continue
            t0 = time.time()
            kap = [kappa_for_delta(p, delta) for p in pars]
            ok = [i for i in range(nasv) if kap[i] is not None]
            pv = []
            for rep in range(a.nrep_refit):
                Tobs = 0.0
                Tnull = numpy.zeros(a.nsim_refit)
                for i in ok:
                    t = data[i][0]
                    sD, sR = simulate_daily(pars[i], kap[i], t, 1, rng)
                    sD, sR = sD[0] - sD[0].mean(), sR[0] - sR[0].mean()
                    q = fit_from(t, sD, sR, fits[i]).x
                    Tobs += r12.tstat(
                        sD[None, 1:], numpy.stack([numpy.ones(len(t) - 1), sD[:-1], (sR - sD)[:-1]], -1)[None]
                    )[1][0]
                    L = numpy.linalg.cholesky(r12.covariance(q, t))
                    n = len(t)
                    Z = rng.standard_normal((a.nsim_refit, 2 * n)) @ L.T
                    zD, zR = Z[:, :n], Z[:, n:]
                    Tnull += r12.tstat(
                        zD[:, 1:], numpy.stack([numpy.ones_like(zD[:, :-1]), zD[:, :-1], (zR - zD)[:, :-1]], -1)
                    )[1]
                Tobs /= len(ok)
                Tnull /= len(ok)
                pv.append((1 + numpy.sum(Tnull >= Tobs)) / (a.nsim_refit + 1))
            pv = numpy.array(pv)
            G.append(
                dict(
                    delta=delta,
                    n_rep=a.nrep_refit,
                    power=float(numpy.mean(pv < 0.05)),
                    P_median=float(numpy.median(pv)),
                )
            )
            print(
                'refit null: delta %.2f: power %.3f (P median %.3f) [%.0f s]'
                % (delta, G[-1]['power'], G[-1]['P_median'], time.time() - t0),
                flush=True,
            )
            res['power_refit_null'] = dict(rows=sorted(G, key=lambda r: r['delta']), nsim_refit=a.nsim_refit)
            json.dump(res, open(a.out, 'w'), indent=1)
