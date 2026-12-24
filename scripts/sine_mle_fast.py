"""
Fast maximum-likelihood fit of the gamma distribution with a sinusoidal log-mean,

    x(t) ~ Gamma(shape=beta, mean = K0 * exp(A * sin(freq * t + phase))),

and a parametric-bootstrap likelihood-ratio test against a constant mean.

Same model, likelihood, parameter bounds and LRT recipe as
sine_parameter_utils.make_param_mle_otu_dict(), with three changes:

1. K0 is profiled out analytically: for fixed (A, freq, phase) its MLE is
   mean(x * exp(-A sin(freq t + phase)))  (SI Eq. S12a), clipped to the same
   bounds as before ([min x, max x]). The search is therefore 3-D.
2. The grid search is vectorised in numpy, and the best few grid points are
   polished with L-BFGS-B. Candidates are compared on the negative
   log-likelihood itself (lmfit's `chisqr` for a scalar objective is the
   objective *squared*, which ranks candidates wrongly when the NLL < 0).
   The phase is optimised without bounds and wrapped to [0, 2*pi).
3. Every bootstrap replicate gets its own random generator spawned from a
   SeedSequence, so replicates are independent and reproducible whatever the
   number of worker processes. (Previously each worker re-imported a module
   that reset the global numpy seed, so workers drew identical replicates.)

4. (2026-10-26) mle_beta_given_mean() gives the joint MLE of the shape: the MLEs of
   K0, A, omega and psi do not depend on beta, so beta solved at the fitted mean is the
   joint optimum. parametric_bootstrap_lrt_joint() compares both models at their joint
   MLEs; the earlier recipe (Eq. S7 shape + residual-variance correction) is kept as
   parametric_bootstrap_lrt().

This module loads no data at import, so joblib workers start quickly.
"""

import numpy
from scipy.optimize import minimize, fsolve, brentq
from scipy.special import gammaln, digamma
from joblib import Parallel, delayed


# Parameter bounds, identical to make_param_mle_otu_dict()
AMP_BOUNDS = (0.001, 10.0)
FREQ_BOUNDS = (2 * numpy.pi / 550, 2 * numpy.pi / 70)

# Grid used for the global search (amplitude x angular frequency x phase)
GRID_AMP = numpy.linspace(AMP_BOUNDS[0], AMP_BOUNDS[1], 41)
GRID_FREQ = numpy.linspace(FREQ_BOUNDS[0], FREQ_BOUNDS[1], 60)
GRID_PHASE = numpy.linspace(0, 2 * numpy.pi, 36, endpoint=False)
N_POLISH = 5


def mle_beta(x):
    """Gamma shape MLE for a constant mean (same as simulation_utils.mle_sigma)."""
    log_mean = numpy.log(numpy.mean(x))
    mean_log = numpy.mean(numpy.log(x))
    s = log_mean - mean_log
    beta_init = (3 - s + numpy.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    f = lambda b: numpy.log(b) - digamma(b) - log_mean + mean_log
    beta = fsolve(f, beta_init)[0]
    sigma = 2 / (beta + 1)
    if sigma >= 2:
        sigma = 1.99
        beta = (2 - sigma) / sigma
    return beta, sigma


def _const(x, beta):
    # parts of the NLL that do not depend on the mean
    """Terms of the gamma negative log-likelihood that do not depend on the mean (shape beta, data x)."""
    M = len(x)
    return -(beta - 1) * numpy.sum(numpy.log(x)) - M * beta * numpy.log(beta) + M * gammaln(beta)


def nll_sine(amp, freq, phase, mean, t, x, beta):
    """Negative log-likelihood; identical to sine_parameter_utils.ll_sine_gamma."""
    xbar = mean * numpy.exp(amp * numpy.sin(freq * t + phase))
    return beta * numpy.sum(x / xbar) + beta * numpy.sum(numpy.log(xbar)) + _const(x, beta)


def nll_constant(x, beta):
    """NLL of the constant-mean model at its MLE mean (= sample mean)."""
    mean = numpy.mean(x)
    return beta * numpy.sum(x) / mean + len(x) * beta * numpy.log(mean) + _const(x, beta), mean


def _profile_mean(s_amp, x, mean_bounds):
    # s_amp: (..., M) array of A*sin(freq t + phase); returns the MLE of K0 for each row
    """Mean that maximizes the likelihood given the oscillation term s_amp, clipped to mean_bounds."""
    m = numpy.mean(x * numpy.exp(-s_amp), axis=-1)
    return numpy.clip(m, mean_bounds[0], mean_bounds[1])


def _profile_nll(theta, t, x, beta, mean_bounds):
    """Negative log-likelihood of the oscillating-mean gamma for theta = (amp, freq, phase), with the mean profiled
    out."""
    amp, freq, phase = theta
    s = amp * numpy.sin(freq * t + phase)
    m = _profile_mean(s, x, mean_bounds)
    return beta * numpy.sum(x * numpy.exp(-s)) / m + beta * (len(x) * numpy.log(m) + numpy.sum(s)) + _const(x, beta)


def _grid_search(t, x, beta, mean_bounds):
    """Profiled NLL on the full grid; returns the N_POLISH best (amp, freq, phase)."""
    best = []  # (nll, amp, freq, phase)
    A = GRID_AMP[:, None, None]
    sum_logx_const = _const(x, beta)
    M = len(x)
    for freq in GRID_FREQ:
        sinp = numpy.sin(freq * t[None, :] + GRID_PHASE[:, None])  # (P, M)
        s = A * sinp[None, :, :]  # (A, P, M)
        e = numpy.exp(-s)
        m = numpy.clip(numpy.mean(x * e, axis=-1), mean_bounds[0], mean_bounds[1])  # (A, P)
        nll = beta * numpy.sum(x * e, axis=-1) / m + beta * (M * numpy.log(m) + numpy.sum(s, axis=-1)) + sum_logx_const
        idx = numpy.argsort(nll, axis=None)[:N_POLISH]
        ia, ip = numpy.unravel_index(idx, nll.shape)
        best.extend((nll[a, p], GRID_AMP[a], freq, GRID_PHASE[p]) for a, p in zip(ia, ip))
    best.sort(key=lambda r: r[0])
    return best[:N_POLISH]


def fit_sine_gamma(t, x, beta):
    """
    MLE of (amp, freq, phase, param_mean) for fixed beta.
    Returns (params_dict, nll, grid_params_dict).
    """
    t = numpy.asarray(t, float)
    x = numpy.asarray(x, float)
    mean_bounds = (numpy.min(x), numpy.max(x))
    candidates = _grid_search(t, x, beta, mean_bounds)

    best_theta, best_nll = None, numpy.inf
    for _, a0, f0, p0 in candidates:
        res = minimize(
            _profile_nll,
            x0=[a0, f0, p0],
            args=(t, x, beta, mean_bounds),
            method='L-BFGS-B',
            bounds=[AMP_BOUNDS, FREQ_BOUNDS, (None, None)],
        )
        if res.fun < best_nll:
            best_nll, best_theta = res.fun, res.x
        # keep the grid point itself if polishing made it worse (should not happen)
        nll0 = _profile_nll([a0, f0, p0], t, x, beta, mean_bounds)
        if nll0 < best_nll:
            best_nll, best_theta = nll0, numpy.array([a0, f0, p0])

    amp, freq, phase = best_theta
    phase = numpy.mod(phase, 2 * numpy.pi)
    mean = float(_profile_mean(amp * numpy.sin(freq * t + phase), x, mean_bounds))
    params = {'amp': float(amp), 'freq': float(freq), 'phase': float(phase), 'param_mean': mean}

    _, a0, f0, p0 = candidates[0]
    grid_mean = float(_profile_mean(a0 * numpy.sin(f0 * t + p0), x, mean_bounds))
    grid = {'amp': float(a0), 'freq': float(f0), 'phase': float(p0), 'param_mean': grid_mean}
    return params, float(best_nll), grid


def fitted_mean(t, params):
    """x_bar(t) = K0 exp(A sin(omega t + psi)) at the fitted parameters."""
    return params['param_mean'] * numpy.exp(
        params['amp'] * numpy.sin(params['freq'] * numpy.asarray(t, float) + params['phase'])
    )


def mle_beta_given_mean(x, xbar):
    """
    MLE of the gamma shape for a given (fitted) mean x_bar(t):
        ln(beta) - psi0(beta) = mean(x / x_bar) - mean(ln(x / x_bar)) - 1.
    The MLEs of K0, A, omega and psi do not depend on beta (beta factors out of their score
    equations), so beta solved here at the fitted mean IS the joint MLE of the oscillating-mean
    gamma model. The right-hand side is >= 0 because r - ln r - 1 >= 0 for every r > 0.
    Returns (beta, sigma) with sigma = 2 / (beta + 1).
    """
    r = numpy.asarray(x, float) / numpy.asarray(xbar, float)
    c = numpy.mean(r) - numpy.mean(numpy.log(r)) - 1.0
    if c <= 0:
        return numpy.inf, 0.0
    beta = brentq(lambda b: numpy.log(b) - digamma(b) - c, 1e-10, 1e10)
    return beta, 2.0 / (beta + 1.0)


def lrt_statistic_joint(t, x):
    """
    lambda = 2 [NLL_const - NLL_sine], each model at its own joint MLE (mean parameters and beta).
    Returns (lambda, sine params, beta_sine, beta_const).
    """
    beta_const, _ = mle_beta(x)
    nll_const, _ = nll_constant(x, beta_const)
    params, _, _ = fit_sine_gamma(t, x, beta_const)  # mean parameters do not depend on beta
    beta_sine, _ = mle_beta_given_mean(x, fitted_mean(t, params))
    nll_osc = nll_sine(params['amp'], params['freq'], params['phase'], params['param_mean'], t, x, beta_sine)
    return 2.0 * (nll_const - nll_osc), params, beta_sine, beta_const


def _bootstrap_replicate_joint(t, M, const_mean, beta_const, seed):
    """One parametric-bootstrap replicate under the constant-mean gamma; returns the joint-shape likelihood-ratio
    statistic."""
    rng = numpy.random.default_rng(seed)
    sim = rng.gamma(shape=beta_const, scale=const_mean / beta_const, size=M)
    lam, _, _, _ = lrt_statistic_joint(t, sim)
    return lam


def parametric_bootstrap_lrt_joint(t, x, n_bootstrap, seed_sequence, n_jobs=-1):
    """
    Textbook parametric-bootstrap LRT of the oscillating mean against a constant mean, with both
    models at their joint MLEs. Null replicates are gamma draws with the constant-mean MLEs
    (mean, beta_const) and are refitted exactly like the data. P = (1 + #{lambda_boot >= lambda_obs}) / (1 + n).
    Returns (p_value, lambda_obs, lambda_boot list).
    """
    t = numpy.asarray(t, float)
    x = numpy.asarray(x, float)
    lambda_obs, _, _, beta_const = lrt_statistic_joint(t, x)
    seeds = seed_sequence.spawn(n_bootstrap)
    lambda_boot = numpy.asarray(
        Parallel(n_jobs=n_jobs, batch_size=8)(
            delayed(_bootstrap_replicate_joint)(t, len(x), numpy.mean(x), beta_const, s) for s in seeds
        )
    )
    p_value = float((1 + numpy.sum(lambda_boot >= lambda_obs)) / (1 + n_bootstrap))
    return p_value, float(lambda_obs), lambda_boot.tolist()


def _bootstrap_replicate(t, M, const_mean, beta_obs, seed):
    """One parametric-bootstrap replicate under the constant-mean gamma; returns the likelihood-ratio statistic
    (oscillating vs constant mean)."""
    rng = numpy.random.default_rng(seed)
    sim = rng.gamma(shape=beta_obs, scale=const_mean / beta_obs, size=M)
    sim_beta, _ = mle_beta(sim)
    nll_const, _ = nll_constant(sim, sim_beta)
    _, nll_osc, _ = fit_sine_gamma(t, sim, sim_beta)
    return 2.0 * (nll_const - nll_osc)


def parametric_bootstrap_lrt(t, x, params, beta, n_bootstrap, seed_sequence, n_jobs=-1):
    """
    Same recipe as sine_parameter_utils.parametric_bootstrap_lrt():
    lambda = 2 (NLL_constant - NLL_sine) at the fitted parameters with shape `beta`;
    null replicates are gamma draws with constant mean and shape `beta`, refitted
    with their own shape estimate. P-value = fraction of replicates >= observed.
    """
    t = numpy.asarray(t, float)
    x = numpy.asarray(x, float)
    nll_const_obs, const_mean = nll_constant(x, beta)
    nll_osc_obs = nll_sine(params['amp'], params['freq'], params['phase'], params['param_mean'], t, x, beta)
    lambda_obs = 2.0 * (nll_const_obs - nll_osc_obs)

    seeds = seed_sequence.spawn(n_bootstrap)
    lambda_boot = Parallel(n_jobs=n_jobs, batch_size=8)(
        delayed(_bootstrap_replicate)(t, len(x), const_mean, beta, s) for s in seeds
    )
    lambda_boot = numpy.asarray(lambda_boot)
    p_value = float(numpy.mean(lambda_boot >= lambda_obs))
    return p_value, float(lambda_obs), lambda_boot.tolist()
