"""
Revision analysis 15: time-reversal test of whether rRNA:rDNA predicts future rDNA (primary test).

For each ASV, with eps_D, eps_R the residuals about the fitted oscillations and xi = eps_R - eps_D:
  T_i(forward)  = t-value of the xi coefficient in the OLS of eps_D(t_{m+k}) on [1, eps_D(t_m), xi(t_m)] (as in r12)
  T_i(reversed) = the same statistic computed on the time-reversed series (sample order reversed)
  Delta_i = T_i(forward) - T_i(reversed),   Delta = mean over ASVs.
Without a directional coupling the joint fluctuations are time-reversible (as for any stationary one-dimensional
diffusion, e.g. the SLM, and sums of independent such processes), so Delta_i is symmetric about zero. A coupling of
rRNA-specific fluctuations into future rDNA makes the process irreversible and Delta > 0.
Null: exact sign-flip permutation over the 21 ASVs (all 2^21 sign patterns). One-sided P (activity predicts > 0).
Also: horizons k = 1..4; added-variable pooled slopes, forward and reversed (for Fig. 4d); power under the coupled model
of r13 (SI Eq. null_coupled), N_rep simulated datasets per nu, sign-flip P from N_flip random sign patterns.
Output: data/revision_ratio_time_reversal.json
Usage: python r15_ratio_time_reversal.py [--pickle PATH] [--out PATH] [--part observed|power|all]   (run from scripts/revision/)
"""

import os, sys, json, pickle, argparse, itertools, numpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r12_ratio_information as r12
import r13_ratio_information_power as r13
import r14_ratio_added_variable as r14

NUS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]


def tvals(eD, eR, k=1):
    """t-value of the rRNA:rDNA fluctuation (xi) coefficient when predicting rDNA k samples ahead, per ASV."""
    xi = eR - eD
    one = numpy.ones_like(eD[:, :-k])
    return r12.tstat(eD[:, k:], numpy.stack([one, eD[:, :-k], xi[:, :-k]], -1))[1]


def delta(eD, eR, k=1):
    """Forward t-values, time-reversed t-values and their difference, per ASV."""
    f = tvals(eD, eR, k)
    b = tvals(eD[:, ::-1], eR[:, ::-1], k)
    return f, b, f - b


def exact_signflip(d):
    """Null distribution of the mean of d over all 2^n sign assignments (exact sign-flip permutation)."""
    signs = numpy.array(list(itertools.product([1, -1], repeat=len(d))), dtype=numpy.int8)
    return (signs @ d) / len(d)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickle', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--part', default='all')
    ap.add_argument('--nrep', type=int, default=500)
    ap.add_argument('--nflip', type=int, default=4000)
    a = ap.parse_args()
    if a.pickle is None or a.out is None:
        sys.path.insert(0, os.path.join(HERE, '..'))
        import config, sine_parameter_utils

        a.pickle = a.pickle or sine_parameter_utils.param_otu_mle_dict_path
        a.out = a.out or os.path.join(config.data_directory, 'revision_ratio_time_reversal.json')
    P = pickle.load(open(a.pickle, 'rb'))
    nasv = len(P['otu_labels'])
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    data = []
    for k in range(nasv):
        t, yD, yR, muD, muR = r12.residuals(P, k)
        eD, eR = yD - muD, yR - muR
        data.append((t, eD - eD.mean(), eR - eR.mean()))

    if a.part in ('observed', 'all'):
        H = []
        for k in (1, 2, 3, 4):
            f, b, d = zip(*[[v[0] for v in delta(eD[None], eR[None], k)] for t, eD, eR in data])
            f, b, d = numpy.array(f), numpy.array(b), numpy.array(d)
            null = exact_signflip(d)
            o = d.mean()
            row = dict(
                horizon_samples=k,
                T_forward=f.tolist(),
                T_reversed=b.tolist(),
                Delta=d.tolist(),
                mean_T_forward=float(f.mean()),
                mean_T_reversed=float(b.mean()),
                mean_Delta=float(o),
                n_positive=int((d > 0).sum()),
                P_greater=float(numpy.mean(null >= o - 1e-12)),
                P_less=float(numpy.mean(null <= o + 1e-12)),
                P_two=float(numpy.mean(numpy.abs(null) >= abs(o) - 1e-12)),
            )
            if k == 1:
                hist, edges = numpy.histogram(null, bins=80)
                row['null_hist'] = dict(counts=hist.tolist(), edges=edges.tolist())
            H.append(row)
            print(
                'k=%d: mean T forward %+.2f, reversed %+.2f, Delta %+.3f (positive %d/%d); sign-flip P(>=) %.3f, P(<=) %.3f, two-sided %.3f'
                % (k, f.mean(), b.mean(), o, row['n_positive'], nasv, row['P_greater'], row['P_less'], row['P_two']),
                flush=True,
            )
        res['horizons'] = H
        # pooled added-variable slopes, forward and reversed (Fig. 4d)
        sl = {}
        for name, rev in (('forward', False), ('reversed', True)):
            xs, ys = zip(
                *[
                    r14.added_variable((eD[::-1] if rev else eD)[None], (eR[::-1] if rev else eR)[None])
                    for t, eD, eR in data
                ]
            )
            x = numpy.concatenate([v[0] for v in xs])
            y = numpy.concatenate([v[0] for v in ys])
            sl[name] = float(numpy.sum(x * y) / numpy.sum(x * x))
        res['pooled_slope'] = sl
        print('pooled added-variable slope: forward %.3f, reversed %.3f' % (sl['forward'], sl['reversed']), flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)

    if a.part in ('power', 'all'):
        rng = numpy.random.default_rng(15)
        pars = [r12.unpack(r12.fit_null(t, eD, eR).x) for t, eD, eR in data]
        rows = []
        for nu in NUS:
            kap = [r13.kappa_for_delta(p, nu) for p in pars]
            D = []
            for i, (t, eD, eR) in enumerate(data):
                sD, sR = r13.simulate_daily(pars[i], kap[i], t, a.nrep, rng)
                sD -= sD.mean(1, keepdims=True)
                sR -= sR.mean(1, keepdims=True)
                D.append(delta(sD, sR)[2])
            D = numpy.array(D)  # (nasv, nrep)
            S = rng.choice([-1, 1], size=(a.nflip, nasv)).astype(float)
            pv = numpy.mean((S @ D) / nasv >= D.mean(0)[None, :] - 1e-12, 0)
            rows.append(
                dict(nu=nu, power=float(numpy.mean(pv < 0.05)), mean_Delta_median=float(numpy.median(D.mean(0))))
            )
            print(
                'nu %.2f: power %.3f, mean Delta median %+.2f' % (nu, rows[-1]['power'], rows[-1]['mean_Delta_median']),
                flush=True,
            )
        res['power'] = dict(rows=rows, n_rep=a.nrep, n_flip=a.nflip)
        json.dump(res, open(a.out, 'w'), indent=1)
