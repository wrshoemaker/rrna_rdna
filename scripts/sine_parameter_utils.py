"""
Fitting oscillations (sinusoidal log-mean) to abundance time series: least-squares and gamma maximum-likelihood fits, the likelihood-ratio bootstrap, saved fit dictionaries and diagnostic plots.
"""
import config
import sys
import copy
import numpy
import utils
import random
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from scipy import stats
from scipy.optimize import leastsq, curve_fit, minimize, brentq
from scipy.special import loggamma, gammaln, polygamma, digamma


import lmfit
from lmfit import Minimizer, create_params, fit_report, conf_interval

# numdifftools also installed
import simulation_utils
from joblib import Parallel, delayed

import pickle


numpy.random.seed(123456789)
random.seed(123456789)


param_otu_dict_path = config.data_directory + 'param_otu_%s%s%sdict.pickle'
param_otu_mle_dict_path = config.data_directory + 'param_otu_mle_dict.pickle'
param_env_dict_path = config.data_directory + 'param_env_dict.pickle'


# param_leastsq_all = ['amp_leastsq', 'freq_leastsq', 'phase_leastsq']
param_no_method_all = ['amp', 'freq', 'phase', 'param_mean']

log10_status_label_dict = {True: 'log10_', False: ''}
clr_status_label_dict = {True: 'clr_', False: ''}
param_label_dict = {'amp': 'Amplitude', 'freq': 'Oscillation timescale (days)', 'phase': 'Phase'}
param_label_no_days_dict = {'amp': 'Amplitude', 'freq': 'Oscillation timescale', 'phase': 'Phase'}

param_label_dict_latex = {'amp': r'$A$', 'freq': r'$\tau^{\mathrm{env}}$', 'phase': r'$\psi$'}


env_variable_all_nested = [
    ['water_temp', 'specific_conductivity', 'dissolved_oxygen'],
    ['salinity', 'secchi_depth', 'ph'],
    ['total_nitrogen', 'total_phosphorus', 'doc'],
]


metadata_dict = utils.build_metadata_dict()
taxonomy_dict = utils.build_taxonomy_dict()

minor_days, major_days, major_labels = utils.get_seasonal_tick_labels()
s_by_s, otu_labels, samples = utils.load_count_data()
s_by_s_dna, s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(s_by_s, otu_labels, samples, min_occupancy=1)


# get days
sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == 'RNA')]])
day_of_year = numpy.asarray([metadata_dict[s]['day_of_year'] for s in samples[(sample_type == 'RNA')]])


def calculate_sine_wave(t, amp, freq, phase, param_mean):

    """amp * sin(freq * t - phase) + param_mean."""
    return amp * numpy.sin(freq * t - phase) + param_mean


def get_param_otu_dict_path(log10_status=True, clr_status=False, otu_to_remove=None):

    """Path of the pickle of least-squares fits for the given transform options."""
    if otu_to_remove == None:
        otu_to_remove_label = ''
    else:
        otu_to_remove_label = 'no_%s_' % otu_to_remove

    log10_status_label = log10_status_label_dict[log10_status]
    clr_status_label = clr_status_label_dict[clr_status]

    param_dict_path_ = param_otu_dict_path % (log10_status_label, clr_status_label, otu_to_remove_label)

    return param_dict_path_


def fcn2min_sine(params, days_afd, afd):
    """Model sine wave, subtract data."""

    amp = params['amp']
    freq = params['freq']
    phase = params['phase']
    param_mean = params['param_mean']

    model = (
        amp * (numpy.cos(phase) * numpy.sin(freq * days_afd) + numpy.sin(phase) * numpy.cos(freq * days_afd))
        + param_mean
    )
    # model = amp*numpy.sin(freq*days_afd - phase) + param_mean

    return model - afd


def fcn2min_sine_clipped(params, days_afd, afd, upper_bound=1):

    """Residuals of a sine model clipped at upper_bound (lmfit objective)."""
    amp = params['amp']
    freq = params['freq']
    phase = params['phase']
    param_mean = params['param_mean']

    model = (
        amp * (numpy.cos(phase) * numpy.sin(freq * days_afd) + numpy.sin(phase) * numpy.cos(freq * days_afd))
        + param_mean
    )

    # reset predictions to upper bound
    model[model > upper_bound] = upper_bound

    return model - afd


def fcn2min_sine_saturated(params, days_afd, afd, saturating_value=0.05):

    """Residuals of a sine model saturating at saturating_value (lmfit objective)."""
    amp = params['amp']
    freq = params['freq']
    phase = params['phase']
    param_mean = params['param_mean']

    model = (
        amp * (numpy.cos(phase) * numpy.sin(freq * days_afd) + numpy.sin(phase) * numpy.cos(freq * days_afd))
        + param_mean
    )

    # reset predictions to upper bound
    model = model / (saturating_value + model)

    return model - afd


def grid_search_sine_wave(days_afd_, afd_, params_, upper_bound=False):

    # upper_bound = True/False
    # saturating effect do to sampling...

    # brute force parameter search

    # default is leastsq
    # , method='leastsq'

    """Brute-force grid search of the least-squares sine fit."""
    if upper_bound == True:
        # fitter = Minimizer(fcn2min_sine_clipped, params_, fcn_args=(days_afd_, afd_, upper_bound))
        fitter = Minimizer(fcn2min_sine_clipped, params_, fcn_args=(days_afd_, afd_, upper_bound))

    else:
        fitter = Minimizer(fcn2min_sine, params_, fcn_args=(days_afd_, afd_))

    # NS = number of grid points along the axes
    # keep = number of best candidates from the brute force method that are stored in the candidates attribute

    # brute force results
    result_brute = fitter.minimize(method='brute', Ns=30, keep=25)

    return result_brute, fitter


def fit_sine_wave_leastsq(days_afd, afd):

    """Least-squares sine fit; returns amplitude, frequency, phase and mean."""
    guess_mean = numpy.mean(afd)
    # mean should be 1 because we rescaled
    # guess_std = 3*numpy.std(afd)#/(2**0.5)/(2**0.5)
    guess_phase = 30  # a month delay
    guess_freq = numpy.pi / 365
    guess_amp = 2

    # model_first_guess = guess_std*numpy.sin(days+guess_phase) + guess_mean
    # model_first_guess = guess_std*numpy.sin(days+guess_phase)

    # Define the function to optimize, in this case, we want to minimize the difference
    # between the actual data and our "guessed" parameters
    # optimize_func = lambda x: x[0]*numpy.sin(x[1]*days+x[2]) + x[3] - afd

    # expand sin so that you only have one nonlinear parameter
    optimize_func = (
        lambda x: x[0] * (numpy.cos(x[2]) * numpy.sin(x[1] * days_afd) + numpy.sin(x[2]) * numpy.cos(x[1] * days_afd))
        + x[3]
        - afd
    )

    # optimize_func = lambda x: x[0]*numpy.sin(x[1]*days+x[2]) + 1 - afd
    # optimize_func = lambda x: x[0]*numpy.sin(x[1]*days+x[2]) - afd

    # est_amp, est_freq, est_phase = leastsq(optimize_func, [guess_amp, guess_freq, guess_phase])[0]
    est_amp, est_freq, est_phase, est_mean = leastsq(optimize_func, [guess_amp, guess_freq, guess_phase, guess_mean])[0]

    return est_amp, est_freq, est_phase, est_mean


def second_rount_optimization(result_brute, fitter):

    # second round of optimization using least-squares with brute force as a starting point
    """Refine each grid-search candidate by least squares and keep the best."""
    best_result_leastsq = copy.deepcopy(result_brute)
    for candidate in result_brute.candidates:
        trial = fitter.minimize(method='leastsq', params=candidate.params)
        if trial.chisqr < best_result_leastsq.chisqr:
            best_result_leastsq = trial
            # best_result_candidate = candidate

    return best_result_leastsq


def ll_gamma(afd, mean_, beta):

    # minimize the negative log-likelihood
    """Negative log-likelihood of a constant-mean gamma."""
    ll = (
        (beta - 1) * sum(numpy.log(afd))
        - (beta / mean_) * sum(afd)
        - len(afd) * beta * numpy.log(mean_ / beta)
        - len(afd) * loggamma(beta)
    )

    return -1 * ll


def nll_constant_gamma(afd, beta):
    # NLL constant-mean gamma model (MLE mean = sample mean)

    """Negative log-likelihood of the constant-mean gamma at the MLE mean; returns (nll, mean)."""
    M = len(afd)
    mean = numpy.mean(afd)
    return (
        -(
            (beta - 1) * numpy.sum(numpy.log(afd))
            - beta * numpy.sum(afd / mean)
            - beta * M * numpy.log(mean / beta)
            - M * gammaln(beta)
        ),
        mean,
    )


def _bootstrap_replicate(days, M, const_mean, beta_obs, params_template):
    """One parametric-bootstrap replicate of the likelihood-ratio statistic under the constant-mean gamma."""
    sim_afd = numpy.random.gamma(shape=beta_obs, scale=const_mean / beta_obs, size=M)
    sim_beta, _ = simulation_utils.mle_sigma(sim_afd)
    nll_const_sim, _ = nll_constant_gamma(sim_afd, sim_beta)

    result_brute, fitter = grid_search_mle_sine_wave(days, sim_afd, params_template, sim_beta)
    result_osc = second_round_optimization_mle(result_brute, fitter, sim_beta, n_jobs=1)
    nll_osc_sim = ll_sine_gamma(result_osc.params, days, sim_afd, sim_beta)

    return 2.0 * (nll_const_sim - nll_osc_sim)


def parametric_bootstrap_lrt(days, afd, best_params_mle, beta_estimate, params_template, n_bootstrap=199, n_jobs=-1):

    # Return:
    # p_value, lambda_obs, lambda_boot

    """Likelihood-ratio test of the oscillating against the constant mean, calibrated by parametric bootstrap."""
    M = len(afd)
    # observed test statistic
    nll_const_obs, const_mean = nll_constant_gamma(afd, beta_estimate)
    nll_osc_obs = ll_sine_gamma(best_params_mle, days, afd, beta_estimate)
    lambda_obs = 2.0 * (nll_const_obs - nll_osc_obs)

    # bootstrap null distribution
    lambda_boot = Parallel(n_jobs=n_jobs)(
        delayed(_bootstrap_replicate)(days, M, const_mean, beta_estimate, params_template) for _ in range(n_bootstrap)
    )

    p_value = float(numpy.mean(numpy.array(lambda_boot) >= lambda_obs))

    return p_value, lambda_obs, lambda_boot


def ll_sine_gamma(params, days_afd, afd, beta):

    # minimize the negative log-likelihood
    """Negative log-likelihood of the gamma with log-mean oscillating as a sine (lmfit objective)."""
    amp = params['amp']
    freq = params['freq']
    phase = params['phase']
    param_mean = params['param_mean']
    # beta = params['beta']

    x_bar_pred = param_mean * numpy.exp(
        amp * (numpy.cos(phase) * numpy.sin(freq * days_afd) + numpy.sin(phase) * numpy.cos(freq * days_afd))
    )

    ll = (
        (beta - 1) * numpy.sum(numpy.log(afd))
        - beta * numpy.sum(afd / x_bar_pred)
        - beta * numpy.sum(numpy.log(x_bar_pred))
        + len(afd) * beta * numpy.log(beta)
        - len(afd) * loggamma(beta)
    )

    return -1 * ll


def second_round_optimization_mle_old(result_brute, fitter, beta):

    # second round of optimization using least-squares with brute force as a starting point
    """Earlier version of second_round_optimization_mle (not used)."""
    best_result_leastsq = copy.deepcopy(result_brute)
    for candidate in result_brute.candidates:
        trial = fitter.minimize(method='lbfgsb', params=candidate.params)
        if trial.chisqr < best_result_leastsq.chisqr:
            best_result_leastsq = trial

    return best_result_leastsq


def _try_candidate(candidate_params, fitter):
    """Refine one grid-search candidate with L-BFGS-B."""
    trial = fitter.minimize(method='lbfgsb', params=candidate_params)
    return trial


def second_round_optimization_mle(result_brute, fitter, beta, n_jobs=1):
    """Refine each grid-search candidate with L-BFGS-B (optionally in parallel) and keep the best."""
    best_result = copy.deepcopy(result_brute)

    if n_jobs == 1:
        # sequential, safe inside subprocesses
        for candidate in result_brute.candidates:
            trial = fitter.minimize(method='lbfgsb', params=candidate.params)
            if trial.chisqr < best_result.chisqr:
                best_result = trial
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_try_candidate)(candidate.params, fitter) for candidate in result_brute.candidates
        )
        best_result = min(results, key=lambda r: r.chisqr)

    return best_result


def grid_search_mle_sine_wave_old(days_afd_, afd_, params_, beta_estimate):

    # minimize the negative log-likelihood
    """Earlier, finer brute-force grid (not used)."""
    fitter = Minimizer(ll_sine_gamma, params_, fcn_args=(days_afd_, afd_, beta_estimate))

    # brute force results
    result_brute = fitter.minimize(method='brute', Ns=30, keep=25)

    return result_brute, fitter


def grid_search_mle_sine_wave(days_afd_, afd_, params_, beta_estimate):
    """Coarse brute-force grid search of the gamma MLE sine fit."""
    fitter = Minimizer(ll_sine_gamma, params_, fcn_args=(days_afd_, afd_, beta_estimate))

    # Coarse pass: 30^4 -> 12^4 = 20,736 evals
    result_coarse = fitter.minimize(method='brute', Ns=12, keep=5)

    # Fine pass: narrow bounds around best coarse candidates
    best_params = result_coarse.params
    for name, param in best_params.items():

        step = (param.max - param.min) / 12
        param.set(min=max(param.min, param.value - 2 * step), max=min(param.max, param.value + 2 * step))

    result_fine = fitter.minimize(method='brute', params=best_params, Ns=15, keep=25)
    return result_fine, fitter


def make_param_env_dict():

    """Fit sine waves to the environmental variables and save the fits."""
    param_dict = {}
    # param_types = ['amp_brute', 'amp_leastsq', 'freq_brute','freq_leastsq', 'phase_brute', 'phase_leastsq', 'param_mean_brute', 'param_mean_leastsq', 'upper_bound']
    for p in param_no_method_all:

        # list for environmental variables because they only have one data_type
        param_dict['%s_brute' % p] = []
        param_dict['%s_leastsq' % p] = []

    param_dict['env_variables_labels'] = utils.env_variable_all

    sys.stderr.write("Fitting sine function to environmental variables...\n")
    sys.stderr.write(", ".join(["Env. variable", "Amplititude", "Frequency", "Phase", "Mean"]) + "\n")

    # environmental analysis....
    for env_variable_idx, env_variable in enumerate(utils.env_variable_all):

        env_variable_array = numpy.asarray([metadata_dict[s][env_variable] for s in samples[(sample_type == 'RNA')]])
        # remove nans
        env_to_keep_idx = ~numpy.isnan(env_variable_array)
        env_variable_array_clean = env_variable_array[env_to_keep_idx]
        days_clean = days[env_to_keep_idx]

        # upper_bound = None
        freq_value = 2 * numpy.pi / 365  # 0.01721420632
        freq_min = 2 * numpy.pi / 550  # 0.01142397328 (365+185)
        freq_max = 2 * numpy.pi / 180  # 0.034906585 (365-185)

        phase_value = numpy.pi
        phase_min = 0
        phase_max = 2 * numpy.pi

        param_mean_value = numpy.mean(env_variable_array)
        param_min_value = min(env_variable_array)
        param_max_value = max(env_variable_array)

        amp_value = 1
        amp_min = 0.01
        amp_max = 14

        params = create_params(
            amp=dict(value=amp_value, min=amp_min, max=amp_max),
            freq=dict(value=freq_value, min=freq_min, max=freq_max),
            phase=dict(value=phase_value, min=phase_min, max=phase_max),
            param_mean=dict(value=param_mean_value, min=param_min_value, max=param_max_value),
        )

        result_brute, fitter = grid_search_sine_wave(days_clean, env_variable_array_clean, params)

        best_params_brute = result_brute.params
        for p in param_no_method_all:
            param_dict['%s_brute' % p].append(best_params_brute[p].value)

        # amp_brute = best_params_brute['amp'].value
        # freq_brute = best_params_brute['freq'].value
        # phase_brute = best_params_brute['phase'].value
        # param_mean_brute = best_params_brute['param_mean'].value

        best_result_leastsq = second_rount_optimization(result_brute, fitter)
        best_params_leastsq = best_result_leastsq.params
        for p in param_no_method_all:
            param_dict['%s_leastsq' % p].append(best_params_leastsq[p].value)

        sys.stderr.write(
            "%s, %.4f, %.4f, %.4f, %.4f\n"
            % (
                env_variable,
                param_dict['amp_leastsq'][env_variable_idx],
                param_dict['freq_leastsq'][env_variable_idx],
                param_dict['phase_leastsq'][env_variable_idx],
                param_dict['param_mean_leastsq'][env_variable_idx],
            )
        )

    sys.stderr.write("Saving parameter dictionary...\n")
    with open(param_env_dict_path, 'wb') as outfile:
        pickle.dump(param_dict, outfile, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stderr.write("Done!\n")


def make_param_otu_dict(log10_status=True, otu_to_remove=None, min_occupancy=1, clr_status=False):

    """Least-squares sine fits to every ASV (rDNA and rRNA) and save them."""
    s_by_s, otu_labels, samples = utils.load_count_data()

    # remove the OTU

    if otu_to_remove != None:
        otu_to_keep_idx = otu_labels != otu_to_remove
        # otu_to_keep_idx = (otu_labels_subset != otu_to_remove)
        # rel_s_by_s_dna = rel_s_by_s_dna[otu_to_keep_idx,:]
        # rel_s_by_s_rna = rel_s_by_s_rna[otu_to_keep_idx,:]
        s_by_s = s_by_s[otu_to_keep_idx, :]
        otu_labels = otu_labels[otu_to_keep_idx]

    if clr_status == True:
        rel_s_by_s_dna, rel_s_by_s_rna, otu_labels_subset = utils.clr_transform(
            s_by_s, otu_labels, samples, min_occupancy=1
        )
        # data_type_all = ['DNA', 'RNA']
        # rescale by subtracting the mean since it's already log transformed
        # rel_s_by_s_dna_rescaled = (rel_s_by_s_dna.T - numpy.mean(rel_s_by_s_dna, axis=1)).T
        # rel_s_by_s_rna_rescaled = (rel_s_by_s_rna.T - numpy.mean(rel_s_by_s_rna, axis=1)).T

        # rel_s_by_s_ratio = rel_s_by_s_rna - rel_s_by_s_dna
        # rel_s_by_s_ratio_rescaled = (rel_s_by_s_ratio.T - numpy.mean(rel_s_by_s_ratio, axis=1)).T

    else:
        # filter out otu
        rel_s_by_s_dna, rel_s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(
            s_by_s, otu_labels, samples, min_occupancy=min_occupancy
        )
        # returns rescaled relative abundance
        # rescale relative abundances by dividing by the mean
        # rel_s_by_s_dna_rescaled = utils.rescale_s_by_s(rel_s_by_s_dna)
        # rel_s_by_s_rna_rescaled = utils.rescale_s_by_s(rel_s_by_s_rna)
        # rel_s_by_s_ratio = rel_s_by_s_rna/rel_s_by_s_dna
        # rel_s_by_s_ratio_rescaled = utils.rescale_s_by_s(rel_s_by_s_ratio)

    param_dict = {}
    param_dict['data'] = {}
    param_dict['data']['days'] = {}
    param_dict['data']['afd'] = {}
    # param_types = ['amp_brute', 'amp_leastsq', 'freq_brute','freq_leastsq', 'phase_brute', 'phase_leastsq', 'param_mean_brute', 'param_mean_leastsq', 'upper_bound']
    for p in param_no_method_all:

        # dictionary for OTUs because each OTU has multiple data types (RNA, DNA, ratio)
        param_dict['%s_brute' % p] = {}
        param_dict['%s_leastsq' % p] = {}

        param_dict['%s_leastsq_lower_ci' % p] = {}
        param_dict['%s_leastsq_upper_ci' % p] = {}

    param_dict['upper_bound'] = {}
    param_dict['otu_labels'] = otu_labels_subset.tolist()

    sys.stderr.write("Fitting sine wave to OTU timeseries...\n")
    sys.stderr.write(", ".join(["OTU", 'Sample type', "Amplititude", "Frequency", "Phase", "Mean"]) + "\n")
    for otu_idx in range(rel_s_by_s_dna.shape[0]):

        # if otu_labels_subset[otu_idx] != 'Otu000050':
        #    continue

        for data_type_idx, data_type in enumerate(['DNA', 'RNA']):

            if data_type == 'DNA':
                # afd = rel_s_by_s_dna_rescaled[otu_idx,:]
                afd = rel_s_by_s_dna[otu_idx, :]

                print(afd)

            elif data_type == 'RNA':
                # afd = rel_s_by_s_rna_rescaled[otu_idx,:]
                afd = rel_s_by_s_rna[otu_idx, :]

            # else:
            #    afd = rel_s_by_s_rescaled_ratio[otu_idx,:]

            days_afd = numpy.copy(days)

            # only log transform if not using CLR
            if clr_status == False:

                if log10_status == True:
                    afd = numpy.log10(afd)

                else:
                    # remove rare outliers
                    to_keep_idx = afd <= 4
                    afd = afd[to_keep_idx]
                    days_afd = days[to_keep_idx]

            # if a parameter does not have finite bounds, then it does need a brute_step attribute specified:
            freq_value = 2 * numpy.pi / 365  # 0.01721420632
            # freq_min = 2*numpy.pi/550 # 0.01142397328 (365+185)
            freq_min = 2 * numpy.pi / 3000  # 0.01142397328 (365+185)
            # freq_max = 2*numpy.pi/180 # 0.034906585 (365-185)
            freq_max = 2 * numpy.pi / 30  # 0.20943951023

            phase_value = numpy.pi
            phase_min = 0
            phase_max = 2 * numpy.pi

            param_mean_value = numpy.mean(afd)

            if clr_status == True:
                amp_value = 1
                amp_min = 1e-3
                amp_max = 40

                # param_mean_min = -2
                # param_mean_max = 2

                print(numpy.mean(afd))

                param_mean_min = numpy.mean(afd) - 1
                param_mean_max = numpy.mean(afd) + 1

            else:

                if log10_status == True:
                    amp_value = 1

                    amp_min = 1e-3
                    amp_max = 3

                    # param_mean_min = numpy.log10(0.7) # -0.15490195998
                    # param_mean_max = numpy.log10(3) # 0.47712125472

                    param_mean_min = -0.5
                    param_mean_max = 0.5

                else:
                    amp_value = 1
                    amp_min = 1e-3
                    amp_max = 5

                    param_mean_min = -1
                    param_mean_max = 0

            params = create_params(
                amp=dict(value=amp_value, min=amp_min, max=amp_max),
                freq=dict(value=freq_value, min=freq_min, max=freq_max),
                phase=dict(value=phase_value, min=phase_min, max=phase_max),
                param_mean=dict(value=param_mean_value, min=param_mean_min, max=param_mean_max),
            )

            upper_bound_dict_otu_1 = {'RNA': 0.2, 'DNA': 0.8}
            # if (otu_labels_subset[otu_idx] == 'Otu000001') and ((data_type == 'RNA') or (data_type== 'DNA')):
            if (otu_labels_subset[otu_idx] == 'Otu000001') and (data_type == 'RNA') and (clr_status == False):
                upper_bound = upper_bound_dict_otu_1[data_type]
                result_brute, fitter = grid_search_sine_wave(days_afd, afd, params, upper_bound=upper_bound)

            else:
                upper_bound = None
                result_brute, fitter = grid_search_sine_wave(days_afd, afd, params)

            # initialize entries for this data type.
            if data_type not in param_dict['amp_brute']:

                param_dict['upper_bound'][data_type] = []
                param_dict['data']['days'][data_type] = []
                param_dict['data']['afd'][data_type] = []
                for p in param_no_method_all:
                    param_dict['%s_brute' % p][data_type] = []
                    param_dict['%s_leastsq' % p][data_type] = []

                    param_dict['%s_leastsq_lower_ci' % p][data_type] = []
                    param_dict['%s_leastsq_upper_ci' % p][data_type] = []

            # best parameters from brute force.
            best_params_brute = result_brute.params

            # def sine_resid(best_params_):
            #    return best_params_['amp']*(numpy.cos(best_params_['phase'])*numpy.sin(best_params_['freq']*days_afd) + numpy.sin(best_params_['phase'])*numpy.cos(best_params_['freq']*days_afd)) + best_params_['param_mean'] - afd

            for p in param_no_method_all:
                param_dict['%s_brute' % p][data_type].append(best_params_brute[p].value)

            best_result_leastsq = second_rount_optimization(result_brute, fitter)
            best_params_leastsq = best_result_leastsq.params
            ci = conf_interval(fitter, best_result_leastsq, sigmas=[0.95])

            for p in param_no_method_all:
                param_dict['%s_leastsq' % p][data_type].append(best_params_leastsq[p].value)
                param_dict['%s_leastsq_lower_ci' % p][data_type].append(ci[p][0][1])
                param_dict['%s_leastsq_upper_ci' % p][data_type].append(ci[p][2][1])

            param_dict['upper_bound'][data_type].append(upper_bound)
            # add AFD and days
            param_dict['data']['days'][data_type].append(days_afd.tolist())
            param_dict['data']['afd'][data_type].append(afd.tolist())

            sys.stderr.write(
                "%s, %s, %.4f, %.4f, %.4f, %.4f\n"
                % (
                    otu_labels_subset[otu_idx],
                    data_type,
                    param_dict['amp_leastsq'][data_type][otu_idx],
                    param_dict['freq_leastsq'][data_type][otu_idx],
                    param_dict['phase_leastsq'][data_type][otu_idx],
                    param_dict['param_mean_leastsq'][data_type][otu_idx],
                )
            )
            # sys.stderr.write("%s, %s, %.4f, %.4f, %.4f, %.4f\n" % (otu_labels_subset[otu_idx], data_type, param_dict['amp_leastsq'][data_type][0], param_dict['freq_leastsq'][data_type][0], param_dict['phase_leastsq'][data_type][0], param_dict['param_mean_leastsq'][data_type][0]))

    param_dict_path_ = get_param_otu_dict_path(log10_status, clr_status, otu_to_remove)
    sys.stderr.write("Saving parameter dictionary...\n")

    with open(param_dict_path_, 'wb') as outfile:
        pickle.dump(param_dict, outfile, protocol=pickle.HIGHEST_PROTOCOL)

    sys.stderr.write("Done!\n")


def make_param_mle_otu_dict(min_occupancy=1, n_bootstrap=1000):

    """Gamma maximum-likelihood sine fits to every ASV (rDNA and rRNA) with the bootstrap test; saves
    param_otu_mle_dict.pickle."""
    s_by_s, otu_labels, samples = utils.load_count_data()
    rel_s_by_s_dna, rel_s_by_s_rna, otu_labels_subset = utils.clr_transform_subset(
        s_by_s, otu_labels, samples, min_occupancy=1
    )

    param_dict = {}
    param_dict['data'] = {}
    param_dict['data']['days'] = {}
    param_dict['data']['clr_afd'] = {}
    param_dict['beta'] = {}
    param_dict['sigma'] = {}
    param_dict['beta_corrected'] = {}
    param_dict['sigma_corrected'] = {}

    # LRT init
    param_dict['lrt_pvalue'] = {}
    param_dict['lrt_lambda'] = {}
    param_dict['lrt_boot_dist'] = {}
    for p in param_no_method_all:

        # dictionary for OTUs because each OTU has multiple data types (RNA, DNA, ratio)
        param_dict['%s_brute' % p] = {}
        param_dict['%s_mle' % p] = {}

        # param_dict['%s_mle_lower_ci' % p] = {}
        # param_dict['%s_mle_upper_ci' % p] = {}

    param_dict['otu_labels'] = otu_labels_subset.tolist()
    sys.stderr.write("Fitting sine wave to OTU timeseries...\n")
    sys.stderr.write(", ".join(["ASV", 'Sample type', "Amplititude", "Frequency", "Phase", "Mean", "P-value"]) + "\n")
    for otu_idx in range(rel_s_by_s_dna.shape[0]):

        for data_type_idx, data_type in enumerate(['DNA', 'RNA']):

            if data_type == 'DNA':
                clr_afd = rel_s_by_s_dna[otu_idx, :]

            elif data_type == 'RNA':
                clr_afd = rel_s_by_s_rna[otu_idx, :]

            days_afd = numpy.copy(days)

            afd_to_keep_idx = ~numpy.isnan(clr_afd)
            clr_afd_clean = clr_afd[afd_to_keep_idx]
            days_afd_clean = days_afd[afd_to_keep_idx]
            afd_clean = numpy.exp(clr_afd_clean)

            freq_value = 2 * numpy.pi / 365  # 0.01721420632
            freq_min = 2 * numpy.pi / 550  # 0.01142397328 (365+185)
            freq_max = 2 * numpy.pi / 70  # 0.034906585 (365-185)

            phase_value = numpy.pi
            phase_min = 0
            phase_max = 2 * numpy.pi

            param_mean_value = numpy.mean(afd_clean)
            param_min_value = min(afd_clean)
            param_max_value = max(afd_clean)

            amp_value = 1
            amp_min = 0.001
            amp_max = 10

            params = create_params(
                amp=dict(value=amp_value, min=amp_min, max=amp_max),
                freq=dict(value=freq_value, min=freq_min, max=freq_max),
                phase=dict(value=phase_value, min=phase_min, max=phase_max),
                param_mean=dict(value=param_mean_value, min=param_min_value, max=param_max_value),
            )

            if data_type not in param_dict['amp_brute']:

                param_dict['data']['days'][data_type] = []
                param_dict['data']['clr_afd'][data_type] = []
                for p in param_no_method_all:
                    param_dict['%s_brute' % p][data_type] = []
                    param_dict['%s_mle' % p][data_type] = []

                    # param_dict['%s_mle_lower_ci' % p][data_type] = []
                    # param_dict['%s_mle_upper_ci' % p][data_type] = []

                param_dict['beta'][data_type] = []
                param_dict['sigma'][data_type] = []
                param_dict['beta_corrected'][data_type] = []
                param_dict['sigma_corrected'][data_type] = []

            # get beta estimate
            beta_estimate, sigma_estimate = simulation_utils.mle_sigma(afd_clean)
            # print(beta_estimate)
            result_brute, fitter = grid_search_mle_sine_wave(days_afd_clean, afd_clean, params, beta_estimate)
            best_params_brute = result_brute.params

            param_dict['beta'][data_type].append(beta_estimate)
            param_dict['sigma'][data_type].append(sigma_estimate)

            for p in param_no_method_all:
                param_dict['%s_brute' % p][data_type].append(best_params_brute[p].value)

            best_result_mle = second_round_optimization_mle(result_brute, fitter, beta_estimate, n_jobs=-1)
            best_params_mle = best_result_mle.params
            # ci = conf_interval(fitter, best_result_mle, sigmas=[0.95])

            # compute beta_corrected from log residuals
            # reconstruct fitted mean at each observed time point
            amp_mle = best_params_mle['amp'].value
            freq_mle = best_params_mle['freq'].value
            phase_mle = best_params_mle['phase'].value
            param_mean_mle = best_params_mle['param_mean'].value

            x_bar_fitted = param_mean_mle * numpy.exp(amp_mle * numpy.sin(freq_mle * days_afd_clean + phase_mle))
            # log residuals: ln(x) - ln(x_bar)
            log_resid = numpy.log(afd_clean) - numpy.log(x_bar_fitted)

            # invert psi_1(beta) = Var[residuals]
            resid_var = numpy.var(log_resid)

            try:
                beta_corrected = brentq(lambda b: polygamma(1, b) - resid_var, a=1e-6, b=1e4)
            except ValueError:
                # fallback if var is outside trigamma range
                beta_corrected = beta_estimate

            sigma_corrected = 2.0 / (1.0 + beta_corrected)

            param_dict['beta_corrected'][data_type].append(beta_corrected)
            param_dict['sigma_corrected'][data_type].append(sigma_corrected)

            for p in param_no_method_all:
                param_dict['%s_mle' % p][data_type].append(best_params_mle[p].value)
                # param_dict['%s_mle_lower_ci' % p][data_type].append(ci[p][0][1])
                # param_dict['%s_mle_upper_ci' % p][data_type].append(ci[p][2][1])

                # if p == 'amp':
                #    print(best_params_mle[p].value)

                # if p == 'freq':
                #    print(2*numpy.pi/best_params_mle[p].value)

            param_dict['data']['days'][data_type].append(days_afd.tolist())
            param_dict['data']['clr_afd'][data_type].append(clr_afd_clean.tolist())

            # LRT
            if data_type not in param_dict['lrt_pvalue']:
                param_dict['lrt_pvalue'][data_type] = []
                param_dict['lrt_lambda'][data_type] = []
                param_dict['lrt_boot_dist'][data_type] = []

            p_value, lambda_obs, lambda_boot = parametric_bootstrap_lrt(
                days=days_afd_clean,
                afd=afd_clean,
                best_params_mle=best_params_mle,
                beta_estimate=beta_corrected,
                params_template=params,
                n_bootstrap=n_bootstrap,
                n_jobs=-1,
            )

            param_dict['lrt_pvalue'][data_type].append(p_value)
            param_dict['lrt_lambda'][data_type].append(lambda_obs)
            param_dict['lrt_boot_dist'][data_type].append(lambda_boot)

            sys.stderr.write(
                "%s, %s, %.4f, %.4f, %.4f, %.4f, lrt_p=%.4f\n"
                % (
                    otu_idx,
                    data_type,
                    param_dict['amp_mle'][data_type][otu_idx],
                    param_dict['freq_mle'][data_type][otu_idx],
                    param_dict['phase_mle'][data_type][otu_idx],
                    param_dict['param_mean_mle'][data_type][otu_idx],
                    p_value,
                )
            )

            # sys.stderr.write("%s, %s, %.4f, %.4f, %.4f, %.4f\n" % (otu_idx, data_type, param_dict['amp_mle'][data_type][otu_idx], param_dict['freq_mle'][data_type][otu_idx], param_dict['phase_mle'][data_type][otu_idx], param_dict['param_mean_mle'][data_type][otu_idx]))

    sys.stderr.write("Saving parameter dictionary...\n")
    with open(param_otu_mle_dict_path, 'wb') as outfile:
        pickle.dump(param_dict, outfile, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stderr.write("Done!\n")


def make_param_mle_otu_dict_fast(
    min_occupancy=1, n_bootstrap=1000, seed=123456789, n_jobs=-1, output_path=None, beta_method='joint_mle'
):
    """
    Faster, corrected version of make_param_mle_otu_dict(). Same model, bounds,
    likelihood and LRT recipe, and the same output dictionary layout, so all
    downstream scripts work unchanged. Differences (see sine_mle_fast.py):
      - K0 (param_mean) is profiled out analytically; vectorised 3-D grid + L-BFGS-B
      - candidates are selected on the NLL (the old code used lmfit's chisqr = NLL^2)
      - each bootstrap replicate has its own seeded generator (the old replicates
        were duplicated across joblib workers)
    '*_brute' entries hold the best grid point; '*_mle' entries the polished optimum.

    beta_method (noise parameter and LRT):
      'joint_mle' (default): beta_joint = MLE of the gamma shape at the fitted oscillating mean,
          which is the joint MLE because the mean parameters do not depend on beta. The LRT
          compares both models at their joint MLEs (sine_mle_fast.parametric_bootstrap_lrt_joint).
      'corrected': the previous recipe (Eq. S7 shape, residual-variance correction, old LRT).
    beta, beta_corrected and beta_joint are stored in every case; noise_params() returns the one
    downstream analyses should use.
    """

    if beta_method not in ('joint_mle', 'corrected'):
        raise ValueError("beta_method must be 'joint_mle' or 'corrected'")

    import sine_mle_fast

    if output_path is None:
        output_path = param_otu_mle_dict_path

    s_by_s, otu_labels, samples = utils.load_count_data()
    rel_s_by_s_dna, rel_s_by_s_rna, otu_labels_subset = utils.clr_transform_subset(
        s_by_s, otu_labels, samples, min_occupancy=min_occupancy
    )

    data_types = ['DNA', 'RNA']
    param_dict = {
        'data': {'days': {}, 'clr_afd': {}},
        'beta': {},
        'sigma': {},
        'beta_corrected': {},
        'sigma_corrected': {},
        'beta_joint': {},
        'sigma_joint': {},
        'nll_mle': {},
        'lrt_pvalue': {},
        'lrt_lambda': {},
        'lrt_boot_dist': {},
    }
    for p in param_no_method_all:
        param_dict['%s_brute' % p] = {}
        param_dict['%s_mle' % p] = {}
    for key in list(param_dict.keys()):
        if key != 'data':
            for data_type in data_types:
                param_dict[key][data_type] = []
    for data_type in data_types:
        param_dict['data']['days'][data_type] = []
        param_dict['data']['clr_afd'][data_type] = []

    param_dict['otu_labels'] = otu_labels_subset.tolist()
    param_dict['settings'] = {
        'n_bootstrap': n_bootstrap,
        'seed': seed,
        'method': 'sine_mle_fast',
        'beta_method': beta_method,
    }

    # one independent random stream per (ASV, data type), reproducible from `seed`
    streams = numpy.random.SeedSequence(seed).spawn(rel_s_by_s_dna.shape[0] * len(data_types))

    sys.stderr.write("Fitting sine wave to OTU timeseries (fast)...\n")
    sys.stderr.write(", ".join(["ASV", 'Sample type', "Amplitude", "Frequency", "Phase", "Mean", "P-value"]) + "\n")
    for otu_idx in range(rel_s_by_s_dna.shape[0]):
        for data_type_idx, data_type in enumerate(data_types):

            clr_afd = rel_s_by_s_dna[otu_idx, :] if data_type == 'DNA' else rel_s_by_s_rna[otu_idx, :]
            keep = ~numpy.isnan(clr_afd)
            clr_afd_clean = clr_afd[keep]
            days_afd_clean = numpy.copy(days)[keep]
            afd_clean = numpy.exp(clr_afd_clean)

            # shape estimate as if the mean were constant (as before)
            beta_estimate, sigma_estimate = sine_mle_fast.mle_beta(afd_clean)

            params_mle, nll_mle, params_grid = sine_mle_fast.fit_sine_gamma(days_afd_clean, afd_clean, beta_estimate)

            # corrected shape from the variance of the log-residuals (as before)
            x_bar_fitted = params_mle['param_mean'] * numpy.exp(
                params_mle['amp'] * numpy.sin(params_mle['freq'] * days_afd_clean + params_mle['phase'])
            )
            resid_var = numpy.var(numpy.log(afd_clean) - numpy.log(x_bar_fitted))
            try:
                beta_corrected = brentq(lambda b: polygamma(1, b) - resid_var, a=1e-6, b=1e4)
            except ValueError:
                beta_corrected = beta_estimate
            sigma_corrected = 2.0 / (1.0 + beta_corrected)

            # joint MLE of the shape at the fitted oscillating mean
            beta_joint, sigma_joint = sine_mle_fast.mle_beta_given_mean(afd_clean, x_bar_fitted)

            stream = streams[otu_idx * len(data_types) + data_type_idx]
            if beta_method == 'joint_mle':
                p_value, lambda_obs, lambda_boot = sine_mle_fast.parametric_bootstrap_lrt_joint(
                    days_afd_clean, afd_clean, n_bootstrap, stream, n_jobs=n_jobs
                )
            else:
                p_value, lambda_obs, lambda_boot = sine_mle_fast.parametric_bootstrap_lrt(
                    days_afd_clean, afd_clean, params_mle, beta_corrected, n_bootstrap, stream, n_jobs=n_jobs
                )

            param_dict['beta'][data_type].append(beta_estimate)
            param_dict['sigma'][data_type].append(sigma_estimate)
            param_dict['beta_corrected'][data_type].append(beta_corrected)
            param_dict['sigma_corrected'][data_type].append(sigma_corrected)
            param_dict['beta_joint'][data_type].append(beta_joint)
            param_dict['sigma_joint'][data_type].append(sigma_joint)
            param_dict['nll_mle'][data_type].append(nll_mle)
            for p in param_no_method_all:
                param_dict['%s_brute' % p][data_type].append(params_grid[p])
                param_dict['%s_mle' % p][data_type].append(params_mle[p])
            param_dict['data']['days'][data_type].append(days_afd_clean.tolist())
            param_dict['data']['clr_afd'][data_type].append(clr_afd_clean.tolist())
            param_dict['lrt_pvalue'][data_type].append(p_value)
            param_dict['lrt_lambda'][data_type].append(lambda_obs)
            param_dict['lrt_boot_dist'][data_type].append(lambda_boot)

            sys.stderr.write(
                "%s, %s, %.4f, %.4f, %.4f, %.4f, lrt_p=%.4f\n"
                % (
                    otu_idx,
                    data_type,
                    params_mle['amp'],
                    params_mle['freq'],
                    params_mle['phase'],
                    params_mle['param_mean'],
                    p_value,
                )
            )

    sys.stderr.write("Saving parameter dictionary to %s ...\n" % output_path)
    with open(output_path, 'wb') as outfile:
        pickle.dump(param_dict, outfile, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stderr.write("Done!\n")


def noise_params(param_dict, data_type):
    """
    (beta list, sigma list) for downstream analyses: the joint MLE when the pickle was made with
    beta_method='joint_mle', otherwise the residual-variance corrected estimate.
    """
    if param_dict.get('settings', {}).get('beta_method') == 'joint_mle':
        return param_dict['beta_joint'][data_type], param_dict['sigma_joint'][data_type]
    return param_dict['beta_corrected'][data_type], param_dict['sigma_corrected'][data_type]


def load_param_otu_dict(log10_status=False, clr_status=False, otu_to_remove=None):

    """Load the least-squares fits."""
    param_dict_path_ = get_param_otu_dict_path(log10_status, clr_status, otu_to_remove)

    dict_ = pickle.load(open(param_dict_path_, "rb"))
    return dict_


def load_param_env_dict():

    """Load the environmental-variable fits."""
    dict_ = pickle.load(open(param_env_dict_path, "rb"))
    return dict_


def plot_otu_1(data_type, log10_status=True, otu_to_remove=False, method='leastsq'):

    """Plot the fit for the most abundant OTU."""
    otu_idx = 0
    otu_label = 'Otu000001'

    param_dict = load_param_otu_dict(log10_status=log10_status, otu_to_remove=otu_to_remove)

    afd = s_by_s_rescaled_rna[otu_idx, :]

    fig, ax = plt.subplots(figsize=(4, 4))

    amp = param_dict['amp_%s' % method][data_type][otu_idx]
    freq = param_dict['freq_%s' % method][data_type][otu_idx]
    phase = param_dict['phase_%s' % method][data_type][otu_idx]
    param_mean = param_dict['param_mean_%s' % method][data_type][otu_idx]

    upper_bound = 0.3

    ax.scatter(days, afd, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type])

    days_range = numpy.linspace(min(days), max(days), 1000)
    model_prediction = amp * numpy.sin(freq * days_range + phase) + param_mean
    model_prediction[model_prediction > upper_bound] = upper_bound
    model_prediction = 10**model_prediction

    ax.plot(days_range, model_prediction, ls='-', lw=1, c=utils.dna_rna_color_dict[data_type])

    ax.set_xlabel("Time (days)", fontsize=10)
    ax.set_ylabel(utils.rescaled_label_dict[data_type], fontsize=10)
    ax.set_title(otu_label, fontsize=11)
    ax.set_yscale('log', basey=10)

    # tick labels

    # minor_days, major_days, major_labels
    ax.set_xlim([0, max(days)])
    ax.set_xticks(minor_days, minor=True)
    ax.set_xticks(major_days, minor=False)
    ax.set_xticklabels(major_labels, minor=False, fontsize=7)

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%sotu_1_%s.png" % (config.analysis_directory, data_type)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_fits(data_type='ratio', log10_status=True, otu_to_remove=None, method='leastsq'):

    """Plot the fits for all ASVs of one data type."""
    param_dict = load_param_otu_dict(log10_status=log10_status, otu_to_remove=otu_to_remove)

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(param_dict['otu_labels'])))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))
            days = numpy.asarray(param_dict['data']['days'][data_type][c])
            afd = numpy.asarray(param_dict['data']['afd'][data_type][c])

            amp = param_dict['amp_%s' % method][data_type][c]
            freq = param_dict['freq_%s' % method][data_type][c]
            phase = param_dict['phase_%s' % method][data_type][c]
            param_mean = param_dict['param_mean_%s' % method][data_type][c]
            upper_bound = param_dict['upper_bound'][data_type][c]

            days_range = numpy.linspace(min(days), max(days), 1000)
            model_prediction = amp * numpy.sin(freq * days_range + phase) + param_mean

            if upper_bound != None:
                upper_bound = float(upper_bound)
                model_prediction[model_prediction > upper_bound] = upper_bound

            if log10_status == True:
                afd = 10**afd
                model_prediction = 10**model_prediction

            ax.scatter(days, afd, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type])
            ax.plot(days_range, model_prediction, ls='-', lw=1, c=utils.dna_rna_color_dict[data_type])
            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel(utils.rescaled_label_dict[data_type], fontsize=10)
            ax.set_title(param_dict['otu_labels'][c], fontsize=11)

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)

            ax.set_ylim([min(afd), max(afd)])

            if log10_status == True:
                ax.set_yscale('log', basey=10)

    if otu_to_remove == None:
        otu_to_remove_label = ''
    else:
        otu_to_remove_label = '_no_%s' % otu_to_remove

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%ssine_fits_%s%s.png" % (config.analysis_directory, data_type, otu_to_remove_label)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_params(log10_status=False, clr_status=False, method='leastsq'):

    """Plot the distributions of the fitted parameters."""
    param_dict = load_param_otu_dict(
        log10_status=log10_status,
        clr_status=clr_status,
    )

    fig = plt.figure(figsize=(12, 8))
    fig.subplots_adjust(bottom=0.15)

    for param_idx, param in enumerate(param_no_method_all):

        # skip parameter mean
        if param == 'param_mean':
            continue

        param_label = '%s_%s' % (param, method)

        ax_dist = plt.subplot2grid((2, 3), (0, param_idx), colspan=1)
        ax_compare = plt.subplot2grid((2, 3), (1, param_idx), colspan=1)

        # ratio as reference
        param_reference_idx = numpy.argsort(param_dict[param_label]['DNA'])

        if param_label == 'amp_leastsq':
            ax_dist.axvline(x=0, lw=2, ls=':', c='k', label='No oscillations')

        elif param_label == 'freq_leastsq':
            # ax_dist.axvline(x=0, lw=2, ls=':', c='k', label='Freq. ' + r'$=0$')
            ax_dist.axvline(x=2 * numpy.pi / 365, lw=2, ls='--', c='k', label='Yearly oscillations')
            ax_dist.axvline(x=2 * numpy.pi / 91.25, lw=2, ls=':', c='k', label='Seasonal oscillations')

        else:
            ax_dist.axvline(x=0, lw=2, ls=':', c='k')

        # for t_idx, t in enumerate(utils.data_type_all):
        for t_idx, t in enumerate(['DNA', 'RNA']):

            param_t = param_dict[param_label][t]

            ax_dist.hist(
                param_t,
                8,
                histtype='step',
                density=True,
                stacked=True,
                fill=False,
                color=utils.dna_rna_color_dict[t],
                label=utils.rescaled_label_clr_dict[t],
            )
            ax_dist.set_xlabel(param_label_dict[param_label], fontsize=11)

            param_t = numpy.asarray(param_t)
            # ax_compare.scatter(param_t[param_reference_idx], list(range(len(param_t))), s=6, color=utils.dna_rna_color_dict[t], zorder=2)
            # ax_compare.plot(param_t, list(range(len(param_t))), lw=1, alpha=0.6, color=utils.dna_rna_color_dict[t], zorder=1)

        ax_dist.set_xlabel(param_label_dict[param_label], fontsize=10)
        ax_dist.set_ylabel("Probability density", fontsize=10)

        param_dna = numpy.asarray(param_dict[param_label]['DNA'])
        param_rna = numpy.asarray(param_dict[param_label]['RNA'])

        param_merged = numpy.concatenate([param_dna, param_rna])

        param_dna_sorted = param_dna[param_reference_idx]
        param_rna_sorted = param_rna[param_reference_idx]
        rho_param = numpy.corrcoef(param_rna_sorted, param_dna_sorted)[0, 1]

        min_param_merged = min(param_merged) / 1.2
        max_param_merged = max(param_merged) * 1.2

        ax_compare.scatter(param_dna_sorted, param_rna_sorted, s=6, color='k', alpha=0.6, zorder=2)
        ax_compare.plot(
            [min_param_merged, max_param_merged],
            [min_param_merged, max_param_merged],
            lw=1,
            ls=':',
            alpha=1,
            color='k',
            zorder=1,
            label='1:1',
        )

        ax_compare.set_xlim([min_param_merged, max_param_merged])
        ax_compare.set_ylim([min_param_merged, max_param_merged])
        # ax_compare.set_xlabel(param_label_dict[param_label], fontsize=10)
        # ax_compare.set_yticks(list(range(len(param_t))))
        # ax_compare.set_yticklabels(otu_labels_subset[param_reference_idx], fontsize=6)

        ax_compare.text(
            0.8,
            0.24,
            r'$\rho^{2} = $' + str(round(rho_param**2, 3)),
            fontsize=10,
            ha='center',
            va='center',
            transform=ax_compare.transAxes,
        )

        ax_compare.set_xlabel('%s, DNA' % param_label_dict[param_label], fontsize=11)
        ax_compare.set_ylabel('%s, RNA' % param_label_dict[param_label], fontsize=11)

        if param_idx == 0:
            ax_dist.legend(loc='upper right', fontsize=6)

        if param_idx == 1:
            ax_dist.legend(loc='upper right', fontsize=6)

        # recreate the fitted curve using the optimized parameters
        # model_fit = est_amp*numpy.sin(est_freq*days+est_phase) + est_mean
        # model_fit = est_amp*numpy.sin(est_freq*days+est_phase)

    fig.subplots_adjust(hspace=0.35, wspace=0.30)
    fig_name = "%ssine_parameters.png" % (config.analysis_directory)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_data_collapse_timeseris(log10_status=True, method='leastsq', env_variable='water_temp'):

    """Plot all rescaled series collapsed onto the sine wave."""
    data_label = [r'$\tilde{x}_{i}^{(d)}(t)$', r'$\tilde{x}_{i}^{(r)}(t)$', r'$\phi_{i}(t)$']
    data_collapse_label = [
        r'$A^{-1}\left (  \tilde{x}_{i}^{(d)}(t) - \left< \tilde{x}_{i}^{(d)} \right> \right )$',
        r'$A^{-1}\left (  \tilde{x}_{i}^{(r)}(t) - \left<   \tilde{x}_{i}^{(d)} \right> \right )$',
        r'$A^{-1}\left (  \phi_{i}(t) - \left<   \tilde{x}_{i}^{(d)} \right> \right )$',
    ]

    param_dict = load_param_otu_dict(log10_status=log10_status)

    fig = plt.figure(figsize=(20, 18))
    fig.subplots_adjust(bottom=0.15)

    # environmental variable
    # env_variable_array = numpy.asarray([metadata_dict[s][env_variable] for s in samples[(sample_type=='RNA')]])
    # remove nans
    # env_to_keep_idx = (~numpy.isnan(env_variable_array))
    # env_variable_array = env_variable_array[env_to_keep_idx]
    # days_env = days[env_to_keep_idx]

    s_by_s, otu_labels, samples = utils.load_count_data()
    s_by_s_dna, s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(
        s_by_s, otu_labels, samples, min_occupancy=1
    )

    # returns rescaled relative abundance
    s_by_s_rescaled_dna = utils.rescale_s_by_s(s_by_s_dna)
    s_by_s_rescaled_rna = utils.rescale_s_by_s(s_by_s_rna)
    s_by_s_rescaled_ratio = s_by_s_rescaled_rna / s_by_s_rescaled_dna

    # temp_idx = param_dict['env_variables']['env_variables_labels'].index(env_variable)

    # amp_temp = param_dict['env_variables']['amp_%s' % method][temp_idx]
    # freq_temp = param_dict['env_variables']['freq_%s' % method][temp_idx]
    # phase_temp = param_dict['env_variables']['phase_%s' % method][temp_idx]
    # param_mean_temp = param_dict['env_variables']['param_mean_%s' % method][temp_idx]

    # rescaled_env_variable_array = (env_variable_array - param_mean_temp)/amp_temp
    # rescaled_days_env = freq_temp*days_env + phase_temp

    for data_type_idx, data_type in enumerate(utils.data_type_all):

        phase_all = []

        ax_data = plt.subplot2grid((3, 3), (0, data_type_idx), colspan=1)
        ax_rescaled_data_y = plt.subplot2grid((3, 3), (1, data_type_idx), colspan=1)
        ax_rescaled_data_xy = plt.subplot2grid((3, 3), (2, data_type_idx), colspan=1)

        for otu_idx in range(s_by_s_rescaled_ratio.shape[0]):

            if data_type == 'DNA':
                afd = s_by_s_rescaled_dna[otu_idx, :]

            elif data_type == 'RNA':
                afd = s_by_s_rescaled_rna[otu_idx, :]

            else:
                afd = s_by_s_rescaled_ratio[otu_idx, :]

            if log10_status == True:
                afd = numpy.log10(afd)
                days_afd = numpy.copy(days)

            else:
                # remove rare outliers
                to_keep_idx = afd <= 4
                afd = afd[to_keep_idx]
                days_afd = days[to_keep_idx]

            amp = param_dict['amp_%s' % method][data_type][otu_idx]
            freq = param_dict['freq_%s' % method][data_type][otu_idx]
            phase = param_dict['phase_%s' % method][data_type][otu_idx]
            param_mean = param_dict['param_mean_%s' % method][data_type][otu_idx]
            # upper_bound = param_dict['upper_bound'][data_type][otu_idx]

            phase_all.append(phase)

            ax_data.scatter(days_afd, afd, s=1, alpha=0.7, c=utils.dna_rna_color_dict[data_type], zorder=2)
            ax_data.plot(days_afd, afd, alpha=0.2, ls='-', lw=0.5, c=utils.dna_rna_color_dict[data_type], zorder=1)

            rescaled_days = freq * days_afd + phase
            afd_rescaled = (afd - param_mean) / amp

            ax_rescaled_data_y.scatter(
                days_afd, afd_rescaled, s=1, alpha=0.7, c=utils.dna_rna_color_dict[data_type], zorder=2
            )
            ax_rescaled_data_y.plot(
                days_afd, afd_rescaled, alpha=0.2, ls='-', lw=0.5, c=utils.dna_rna_color_dict[data_type], zorder=1
            )

            ax_rescaled_data_xy.scatter(
                rescaled_days, afd_rescaled, s=1, alpha=0.7, c=utils.dna_rna_color_dict[data_type], zorder=2
            )
            ax_rescaled_data_xy.plot(
                rescaled_days, afd_rescaled, alpha=0.2, ls='-', lw=0.5, c=utils.dna_rna_color_dict[data_type], zorder=1
            )

            # ax.set_xlabel("Time (days)", fontsize=10)
        # plot environmental variables
        # ax_rescaled_data_y.plot(days_env, rescaled_env_variable_array, alpha=1, ls='-', lw=3, c='k', zorder=4, label='Param. rescaled water temp.')
        # ax_rescaled_data_xy.plot(rescaled_days_env, rescaled_env_variable_array, alpha=1, ls='-', lw=3, c='k', zorder=4, label='Param. rescaled water temp.')

        phase_all = numpy.asarray(phase_all)

        # ax.set_xlabel("Time (days), " + r'$t$', fontsize=10)
        ax_data.set_title(utils.sample_label_dict[data_type], fontsize=12)
        ax_data.set_xlabel("Time (days), " + r'$t$', fontsize=12)
        ax_data.set_ylabel("Rescaled relative abundance, " + data_label[data_type_idx], fontsize=12)

        ax_rescaled_data_y.set_xlabel("Time (days), " + r'$t$', fontsize=12)
        ax_rescaled_data_y.set_ylabel(
            "Parameter rescaled relative\nabundance, " + data_collapse_label[data_type_idx], fontsize=12
        )

        ax_rescaled_data_xy.set_xlabel(
            "Parameter rescaled time, " + r'$ \frac{t}{\tau_{i, env}} + \psi_{i}$', fontsize=12
        )
        ax_rescaled_data_xy.set_ylabel(
            "Parameter rescaled relative\nabundance, " + data_collapse_label[data_type_idx], fontsize=12
        )

        if data_type_idx == 0:
            ax_rescaled_data_y.legend(loc='lower right')
            ax_rescaled_data_xy.legend(loc='lower right')

        ax_data.set_xlim([0, max(days)])
        ax_data.set_xticks(minor_days, minor=True)
        ax_data.set_xticks(major_days, minor=False)
        ax_data.set_xticklabels(major_labels, minor=False, fontsize=7)

        ax_rescaled_data_y.set_xlim([0, max(days)])
        ax_rescaled_data_y.set_xticks(minor_days, minor=True)
        ax_rescaled_data_y.set_xticks(major_days, minor=False)
        ax_rescaled_data_y.set_xticklabels(major_labels, minor=False, fontsize=7)

        # ax_rescaled_data_xy.set_xlim([0, max(rescaled_days)])
        # ax_rescaled_data_xy.set_xticks(minor_days, minor=True)
        # ax_rescaled_data_xy.set_xticks(major_days, minor=False)
        # ax_rescaled_data_xy.set_xticklabels(major_labels, minor=False, fontsize=7)

        # if data_type_idx == 0:
        #    ax.legend(loc='lower left')

    fig.subplots_adjust(hspace=0.25, wspace=0.30)
    fig_name = "%sdata_collapse_timeseries.png" % config.analysis_directory
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_rna_dna_residuals():

    """Plot residuals of rRNA against rDNA."""
    s_by_s, otu_labels, samples = utils.load_count_data()
    s_by_s_dna, s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(
        s_by_s, otu_labels, samples, min_occupancy=1
    )

    # returns rescaled relative abundance
    s_by_s_rescaled_dna = utils.rescale_s_by_s(s_by_s_dna)
    s_by_s_rescaled_rna = utils.rescale_s_by_s(s_by_s_rna)
    # s_by_s_rescaled_ratio = s_by_s_rescaled_rna/s_by_s_rescaled_dna

    # get days
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == 'RNA')]])

    param_dict = load_param_otu_dict(log10_status=True)

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(otu_labels_subset)))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            afd_dna = s_by_s_rescaled_dna[c, :]
            afd_rna = s_by_s_rescaled_rna[c, :]

            afd_log10_dna = numpy.log10(afd_dna)
            afd_log10_rna = numpy.log10(afd_rna)

            afd_log10_dna_predicted = (
                param_dict['amp_leastsq']['DNA'][c]
                * numpy.sin(param_dict['freq_leastsq']['DNA'][c] * days + param_dict['phase_leastsq']['DNA'][c])
                + param_dict['param_mean_leastsq']['DNA'][c]
            )
            afd_log10_rna_predicted = (
                param_dict['amp_leastsq']['RNA'][c]
                * numpy.sin(param_dict['freq_leastsq']['RNA'][c] * days + param_dict['phase_leastsq']['RNA'][c])
                + param_dict['param_mean_leastsq']['RNA'][c]
            )

            resid_afd_log10_dna = afd_log10_dna - afd_log10_dna_predicted
            resid_afd_log10_rna = afd_log10_rna - afd_log10_rna_predicted

            ax.hist(
                resid_afd_log10_dna,
                bins=15,
                color=utils.dna_rna_color_dict['DNA'],
                alpha=0.7,
                density=True,
                zorder=2,
                label='DNA',
            )
            ax.hist(
                resid_afd_log10_rna,
                bins=15,
                color=utils.dna_rna_color_dict['RNA'],
                alpha=0.7,
                density=True,
                zorder=1,
                label='RNA',
            )

            ax.set_xlabel("Residuals of sine model", fontsize=10)

            ax.set_title(param_dict['otu_labels'][c], fontsize=11)

            if c == 0:
                ax.legend(loc='lower right')

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%srna_dna_residuals.png" % config.analysis_directory
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_residuals(data_type='RNA', otu_to_remove=None, method='mle'):

    """Plot the residuals of the fits for one data type."""
    s_by_s, otu_labels, samples = utils.load_count_data()

    if otu_to_remove != None:
        otu_to_keep_idx = otu_labels != otu_to_remove
        s_by_s = s_by_s[otu_to_keep_idx, :]
        otu_labels = otu_labels[otu_to_keep_idx]

    clr_s_by_s_dna, clr_s_by_s_rna, occupancy_idx, otu_labels_subset, n_reads_dna_occupancy, n_reads_rna_occupancy = (
        utils.clr_transform(s_by_s, otu_labels, samples)
    )
    # get days
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == data_type)]])

    # param_dict =  load_param_otu_dict(log10_status=False, clr_status=True)
    param_dict = pickle.load(open(param_otu_mle_dict_path, 'rb'))

    days = param_dict['data']['days'][data_type]
    afd = param_dict['data']['clr_afd'][data_type]

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(afd)))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            days_c = days[c]
            afd_c = afd[c]
            # afd_c = clr_s_by_s_rna_subset[c,:]

            amp = param_dict['amp_%s' % method][data_type][c]
            freq = param_dict['freq_%s' % method][data_type][c]
            phase = param_dict['phase_%s' % method][data_type][c]
            param_mean = param_dict['param_mean_%s' % method][data_type][c]
            # upper_bound = param_dict['upper_bound'][data_type][c]
            beta = param_dict['beta'][data_type][c]
            sigma = 2 / (beta + 1)

            days_c = numpy.asarray(days_c)

            days_range = numpy.linspace(min(days_c), max(days_c), 1000)

            if sigma < 2:
                model_prediction = (
                    amp * numpy.sin(freq * days_c + phase) + numpy.log(param_mean) + numpy.log(1 - sigma / 2)
                )
            else:
                model_prediction = (
                    amp * numpy.sin(freq * days_c + phase) + numpy.log(param_mean) + numpy.log(1 - sigma / 2)
                )

            resid = afd_c - model_prediction

            ax.scatter(days_c, resid, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type], zorder=2)
            # ax.axhline(y=0, ls=':', lw=2, zorder=0, c='k')#')
            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel("Residuals, " + utils.rescaled_label_clr_dict[data_type], fontsize=10)
            ax.set_title(otu_labels_subset[c], fontsize=11)

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days_c)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)
            # max_ = numpy.absolute(max(residuals))
            # ax.set_ylim([-1*max_, max_])

            # if (chunk_idx == 0) and (c_idx == 0):
            #    ax.legend(loc='upper right', fontsize=6)

    if otu_to_remove == None:
        otu_to_remove_label = ''
    else:
        otu_to_remove_label = '_no_%s' % otu_to_remove

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_residuals_%s%s.png" % (config.analysis_directory, data_type, otu_to_remove_label)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_compare_rna_dna_residuals():

    # minor_days, major_days, major_labels = utils.get_seasonal_tick_labels()

    """Compare residual distributions of rRNA and rDNA."""
    s_by_s, otu_labels, samples = utils.load_count_data()
    s_by_s_dna, s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(
        s_by_s, otu_labels, samples, min_occupancy=1
    )

    # returns rescaled relative abundance
    s_by_s_rescaled_dna = utils.rescale_s_by_s(s_by_s_dna)
    s_by_s_rescaled_rna = utils.rescale_s_by_s(s_by_s_rna)
    s_by_s_rescaled_ratio = s_by_s_rescaled_rna / s_by_s_rescaled_dna

    # get days
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == 'RNA')]])

    param_dict = load_param_otu_dict(log10_status=True)

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(otu_labels_subset)))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            afd_dna = s_by_s_rescaled_dna[c, :]
            afd_rna = s_by_s_rescaled_rna[c, :]

            afd_log10_dna = numpy.log10(afd_dna)
            afd_log10_rna = numpy.log10(afd_rna)

            afd_log10_dna_predicted = (
                param_dict['amp_leastsq']['DNA'][c]
                * numpy.sin(param_dict['freq_leastsq']['DNA'][c] * days + param_dict['phase_leastsq']['DNA'][c])
                + param_dict['param_mean_leastsq']['DNA'][c]
            )
            afd_log10_rna_predicted = (
                param_dict['amp_leastsq']['RNA'][c]
                * numpy.sin(param_dict['freq_leastsq']['RNA'][c] * days + param_dict['phase_leastsq']['RNA'][c])
                + param_dict['param_mean_leastsq']['RNA'][c]
            )

            resid_afd_log10_dna = afd_log10_dna - afd_log10_dna_predicted
            resid_afd_log10_rna = afd_log10_rna - afd_log10_rna_predicted

            ax.scatter(resid_afd_log10_dna, resid_afd_log10_rna, s=8, alpha=1, c='k', zorder=2)
            # ax.set_xlim([0, max(days)])
            # ax.set_xticks(minor_days, minor=True)
            # ax.set_xticks(major_days, minor=False)
            # ax.set_xticklabels(major_labels, minor=False, fontsize=7)

            ax.set_xlabel("Residuals of sine model, DNA", fontsize=10)
            ax.set_ylabel("Residuals of sine model, RNA", fontsize=10)

            merge_resid = numpy.concatenate((resid_afd_log10_dna, resid_afd_log10_rna), axis=None)

            min_resid = min(merge_resid)
            max_resid = max(merge_resid)

            ax.set_xlim([min_resid, max_resid])
            ax.set_ylim([min_resid, max_resid])

            ax.plot([min_resid, max_resid], [min_resid, max_resid], ls=':', lw=2, zorder=1, label='1:1')
            ax.set_title(param_dict['otu_labels'][c], fontsize=11)

            # correlation
            rho = numpy.corrcoef(resid_afd_log10_dna, resid_afd_log10_rna)[0, 1]

            ax.text(
                0.24,
                0.8,
                r'$\rho^{2} = $' + str(round(rho**2, 3)),
                fontsize=15,
                ha='center',
                va='center',
                transform=ax.transAxes,
            )

            slope, intercept, r_value, p_value, std_err = stats.linregress(resid_afd_log10_dna, resid_afd_log10_rna)
            x_range_ = numpy.linspace(min_resid * 1.2, max_resid * 0.8, 10000)
            y_fit_range = slope * x_range_ + intercept
            ax.plot(x_range_, y_fit_range, lw=2.5, ls='--', c='k', label='OLS regression', zorder=3)

            if c == 0:
                ax.legend(loc='lower right')

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%scompare_rna_dna_residuals.png" % config.analysis_directory
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_sine_residuals_all():

    """Plot all residuals about the fitted sine."""
    fig = plt.figure(figsize=(12, 4))
    fig.subplots_adjust(bottom=0.15)

    param_dict = load_param_otu_dict(log10_status=True)

    s_by_s, otu_labels, samples = utils.load_count_data()
    s_by_s_dna, s_by_s_rna, otu_labels_subset = utils.subset_s_by_s_occupancy(
        s_by_s, otu_labels, samples, min_occupancy=1
    )

    # returns rescaled relative abundance
    s_by_s_rescaled_dna = utils.rescale_s_by_s(s_by_s_dna)
    s_by_s_rescaled_rna = utils.rescale_s_by_s(s_by_s_rna)
    s_by_s_rescaled_ratio = s_by_s_rescaled_rna / s_by_s_rescaled_dna

    s_by_s_rescaled_dna_log = numpy.log10(s_by_s_rescaled_dna)
    s_by_s_rescaled_rna_log = numpy.log10(s_by_s_rescaled_rna)
    s_by_s_rescaled_ratio_log = numpy.log10(s_by_s_rescaled_ratio)

    s_by_s_rescaled_log_dict = {
        'DNA': s_by_s_rescaled_dna_log,
        'RNA': s_by_s_rescaled_rna_log,
        'ratio': s_by_s_rescaled_ratio_log,
    }

    for d_idx, d in enumerate(utils.data_type_all):

        ax = plt.subplot2grid((1, 3), (0, d_idx))

        s_by_s_rescaled = s_by_s_rescaled_log_dict[d]

        resid_all = []
        hist_resid_all = []
        for otu_i_idx in range(len(otu_labels_subset)):

            resid_i = s_by_s_rescaled[otu_i_idx, :] - (
                param_dict['amp_leastsq'][d][otu_i_idx]
                * numpy.sin(param_dict['freq_leastsq'][d][otu_i_idx] * days + param_dict['phase_leastsq'][d][otu_i_idx])
                + param_dict['param_mean_leastsq'][d][otu_i_idx]
            )

            # rescaled_resid_i = (resid_i - numpy.mean(resid_i))/numpy.std(resid_i)
            hist_resid_i, bins_resid_i = utils.get_hist_and_bins(resid_i, bins=10)
            ax.scatter(bins_resid_i, hist_resid_i, s=7, color=utils.dna_rna_color_dict[d], alpha=0.7, lw=1)

            hist_resid_all.append(hist_resid_i)

            resid_all.append(resid_i)

        resid_all = numpy.concatenate(resid_all).ravel()
        hist_resid_all = numpy.concatenate(hist_resid_all).ravel()

        # fit loggamma
        shape_gamma, loc_gamma, scale_gamma = stats.loggamma.fit(resid_all)
        x = numpy.linspace(
            stats.loggamma.ppf(0.001, shape_gamma, loc=loc_gamma, scale=scale_gamma),
            stats.loggamma.ppf(0.999, shape_gamma, loc=loc_gamma, scale=scale_gamma),
            100,
        )
        pdf_loggamma_to_plot = stats.loggamma.pdf(x, shape_gamma, loc=loc_gamma, scale=scale_gamma)
        ax.plot(x, pdf_loggamma_to_plot, 'k', ls='--', lw=3, label='Gamma')

        ax.set_ylim([min(hist_resid_all), max(hist_resid_all)])

        print(shape_gamma * scale_gamma, shape_gamma)

        ax.set_yscale('log', basey=10)
        ax.set_title(utils.sample_label_dict[d], fontsize=12)
        ax.set_xlabel("Residuals of sine fit", fontsize=10)
        ax.set_ylabel("Probability density", fontsize=10)

        if d_idx == 0:
            ax.legend(loc='upper left', fontsize=10)

        # afd_log10_dna_predicted =

    fig.subplots_adjust(hspace=0.35, wspace=0.25)
    fig_name = "%ssine_residuals.png" % config.analysis_directory
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_time_vs_residuals(data_type='ratio', log10_status=True, otu_to_remove=None, method='leastsq'):

    """Plot residuals over time for every ASV."""
    param_dict = load_param_otu_dict(log10_status=log10_status, otu_to_remove=otu_to_remove)

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(param_dict['otu_labels'])))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))
            days = numpy.asarray(param_dict['data']['days'][data_type][c])
            afd = numpy.asarray(param_dict['data']['afd'][data_type][c])

            amp = param_dict['amp_%s' % method][data_type][c]
            freq = param_dict['freq_%s' % method][data_type][c]
            phase = param_dict['phase_%s' % method][data_type][c]
            param_mean = param_dict['param_mean_%s' % method][data_type][c]
            upper_bound = param_dict['upper_bound'][data_type][c]

            # days_range = numpy.linspace(min(days), max(days), 1000)
            model_prediction = amp * numpy.sin(freq * days + phase) + param_mean

            if upper_bound != None:
                upper_bound = float(upper_bound)
                model_prediction[model_prediction > upper_bound] = upper_bound

            # if log10_status == True:
            #    afd = 10**afd
            #    model_prediction = 10**model_prediction

            residuals = afd - model_prediction

            ax.scatter(days, residuals, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type], zorder=1)
            ax.axhline(y=0, ls=':', lw=2, zorder=0)  #')
            # ax.plot(days_range, model_prediction, ls='-', lw=1, c=utils.dna_rna_color_dict[data_type])
            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel(utils.rescaled_label_dict[data_type] + ' residuals', fontsize=10)
            ax.set_title(param_dict['otu_labels'][c], fontsize=11)

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)
            max_ = numpy.absolute(max(residuals))
            ax.set_ylim([-1 * max_, max_])

            # if log10_status == True:
            #    ax.set_yscale('log', basey=10)

    if otu_to_remove == None:
        otu_to_remove_label = ''
    else:
        otu_to_remove_label = '_no_%s' % otu_to_remove

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_residuals_%s%s.png" % (config.analysis_directory, data_type, otu_to_remove_label)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_rescaled_data_with_vs_without_otu1(data_type='RNA', log10_status=True):

    """Compare rescaled data with and without the most abundant OTU."""
    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    param_dict = load_param_otu_dict(log10_status=log10_status)
    param_dict_no_otu1 = load_param_otu_dict(log10_status=log10_status, otu_to_remove='Otu000001')

    idx_all = list(range(len(param_dict_no_otu1['otu_labels'])))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))
            days = numpy.asarray(param_dict['data']['days'][data_type][c + 1])
            afd = numpy.asarray(param_dict['data']['afd'][data_type][c + 1])

            days_no_otu1 = numpy.asarray(param_dict_no_otu1['data']['days'][data_type][c])
            afd_no_otu1 = numpy.asarray(param_dict_no_otu1['data']['afd'][data_type][c])

            ax.set_xlabel("Time (days), " + r'$t$', fontsize=12)
            ax.set_ylabel("Rescaled relative abundance", fontsize=12)

            # ax.scatter(days, afd, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type], zorder=2, label='W/ OTU1')
            ax.scatter(
                days_no_otu1,
                afd_no_otu1,
                s=8,
                alpha=1,
                facecolors='none',
                edgecolors=utils.dna_rna_color_dict[data_type],
                zorder=2,
                label='W/out OTU1',
            )
            # ax.plot(days, afd, lw=1, ls='-', c='k', zorder=1)
            ax.plot(days_no_otu1, afd_no_otu1, lw=1, ls=':', c='k', zorder=1)

            ax.set_title(param_dict_no_otu1['otu_labels'][c], fontsize=11)

            ax.axhline(y=0, ls=':', lw=2, zorder=0)  #')

            ax.set_xlim([0, max(days)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)

            if c == 0:
                ax.legend(loc='lower right')

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%swith_vs_without_otu1_%s.png" % (config.analysis_directory, data_type)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_time_vs_abundance_clr(data_type='RNA', otu_to_remove=None, method='mle'):

    """Plot CLR abundance over time for every ASV (Figs. S9 and S10)."""
    s_by_s, otu_labels, samples = utils.load_count_data()

    if otu_to_remove != None:
        otu_to_keep_idx = otu_labels != otu_to_remove
        s_by_s = s_by_s[otu_to_keep_idx, :]
        otu_labels = otu_labels[otu_to_keep_idx]

    # clr_s_by_s_dna, clr_s_by_s_rna, occupancy_idx, otu_labels_subset, n_reads_dna_occupancy, n_reads_rna_occupancy = utils.clr_transform(s_by_s, otu_labels, samples)

    # get days
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == data_type)]])

    param_dict = pickle.load(open(param_otu_mle_dict_path, 'rb'))

    days = param_dict['data']['days'][data_type]
    afd = param_dict['data']['clr_afd'][data_type]
    otu_labels = param_dict['otu_labels']

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(afd)))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    asv_count = 0
    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            days_c = days[c]
            afd_c = afd[c]
            # afd_c = clr_s_by_s_rna_subset[c,:]

            amp = param_dict['amp_%s' % method][data_type][c]
            freq = param_dict['freq_%s' % method][data_type][c]
            phase = param_dict['phase_%s' % method][data_type][c]
            param_mean = param_dict['param_mean_%s' % method][data_type][c]
            # upper_bound = param_dict['upper_bound'][data_type][c]
            beta = param_dict['beta_corrected'][data_type][c]
            sigma = 2 / (beta + 1)

            days_range = numpy.linspace(min(days_c), max(days_c), 1000)

            if sigma < 2:
                model_prediction = (
                    amp * numpy.sin(freq * days_range + phase) + numpy.log(param_mean) + numpy.log(1 - sigma / 2)
                )
            else:
                model_prediction = (
                    amp * numpy.sin(freq * days_range + phase) + numpy.log(param_mean) + numpy.log(1 - sigma / 2)
                )

            ax.plot(
                days_range,
                model_prediction,
                ls='-',
                lw=3,
                c=utils.dna_rna_color_dict[data_type],
                zorder=1,
                label=r'$\left\langle \mathrm{ln} \, x_{i}(t) \right\rangle$',
            )

            ax.scatter(days_c, afd_c, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type], zorder=2)
            # ax.axhline(y=0, ls=':', lw=2, zorder=0, c='k')#')
            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel("CLR-transformed abundance, " + utils.rescaled_label_clr_dict[data_type], fontsize=10)
            ax.set_title(
                'ASV %d (%s)' % (asv_count + 1, taxonomy_dict[param_dict['otu_labels'][asv_count]]['family']),
                fontsize=11,
            )

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days_c)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)
            # max_ = numpy.absolute(max(residuals))
            # ax.set_ylim([-1*max_, max_])

            if (chunk_idx == 0) and (c_idx == 0):
                ax.legend(loc='upper right', fontsize=6)

            asv_count += 1

    if otu_to_remove == None:
        otu_to_remove_label = ''
    else:
        otu_to_remove_label = '_no_%s' % otu_to_remove

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_abundance_clr_%s%s.png" % (config.analysis_directory, data_type, otu_to_remove_label)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_clr_abundance_with_vs_without_otu1(data_type='RNA'):

    """Compare CLR abundances with and without the most abundant OTU."""
    s_by_s, otu_labels, samples = utils.load_count_data()

    otu_to_keep_idx = otu_labels != 'Otu000001'
    s_by_s_no_otu1 = s_by_s[otu_to_keep_idx]
    otu_labels_no_otu1 = otu_labels[otu_to_keep_idx]

    clr_s_by_s_dna, clr_s_by_s_rna, occupancy_idx, otu_labels_subset = utils.clr_transform(s_by_s, otu_labels, samples)
    clr_s_by_s_dna_subset = clr_s_by_s_dna[occupancy_idx, :]
    clr_s_by_s_rna_subset = clr_s_by_s_rna[occupancy_idx, :]
    clr_s_by_s_no_otu1_dna, clr_s_by_s_no_otu1_rna, otu_labels_no_otu1_subset = utils.clr_transform(
        s_by_s_no_otu1, otu_labels_no_otu1, samples
    )

    # get days
    sample_type = numpy.asarray([metadata_dict[s]['sample_type'] for s in samples])
    days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type == data_type)]])

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(clr_s_by_s_no_otu1_dna.shape[0]))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            if data_type == 'DNA':
                clr_c = clr_s_by_s_dna[c + 1, :]
                clr_no_otu1_c = clr_s_by_s_no_otu1_dna[c, :]

            else:
                clr_c = clr_s_by_s_rna[c + 1, :]
                clr_no_otu1_c = clr_s_by_s_no_otu1_rna[c, :]

            # rescale by mean for comparison
            clr_c = clr_c - numpy.mean(clr_c)
            clr_no_otu1_c = clr_no_otu1_c - numpy.mean(clr_no_otu1_c)

            ax.scatter(days, clr_c, s=8, alpha=1, c=utils.dna_rna_color_dict[data_type], zorder=2, label='W/ OTU1')
            ax.plot(days, clr_c, lw=1, ls='-', c='k', zorder=1)

            ax.scatter(
                days,
                clr_no_otu1_c,
                s=8,
                alpha=1,
                facecolors='none',
                edgecolors=utils.dna_rna_color_dict[data_type],
                zorder=2,
                label='W/out OTU1',
            )
            ax.plot(days, clr_no_otu1_c, lw=1, ls=':', c='k', zorder=1)

            ax.set_title(otu_labels_no_otu1_subset[c], fontsize=11)
            # ax.axhline(y=0, ls=':', lw=2, zorder=0)#')

            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel("Rescaled CLR transformed abundance", fontsize=8)

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_abundance_w_vs_wout_otu1_clr_%s.png" % (config.analysis_directory, data_type)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_time_vs_clr_ratio(method='mle'):

    # s_by_s, otu_labels, samples = utils.load_count_data()
    # clr_s_by_s_dna, clr_s_by_s_rna, otu_labels_subset = utils.clr_transform_subset(s_by_s, otu_labels, samples)

    # get days
    # param_dict =  load_param_otu_dict(log10_status=False, clr_status=True)
    """Plot rRNA:rDNA over time for every ASV (earlier version of Fig. S21)."""
    param_dict = pickle.load(open(param_otu_mle_dict_path, 'rb'))

    days_dna = param_dict['data']['days']['DNA']
    afd_dna = param_dict['data']['clr_afd']['DNA']

    days_rna = param_dict['data']['days']['RNA']
    afd_rna = param_dict['data']['clr_afd']['RNA']

    otu_labels = param_dict['otu_labels']

    fig = plt.figure(figsize=(20, 20))
    fig.subplots_adjust(bottom=0.15)

    idx_all = list(range(len(afd_rna)))
    chunk_all = [idx_all[x : x + 5] for x in range(0, len(idx_all), 5)]

    asv_count = 0
    for chunk_idx, chunk in enumerate(chunk_all):

        for c_idx, c in enumerate(chunk):

            ax = plt.subplot2grid((len(chunk_all), len(chunk_all[0])), (chunk_idx, c_idx))

            days_dna_c = numpy.asarray(days_dna[asv_count])
            days_rna_c = numpy.asarray(days_rna[asv_count])

            afd_dna_c = numpy.asarray(afd_dna[asv_count])
            afd_rna_c = numpy.asarray(afd_rna[asv_count])

            days_intersect_c = numpy.intersect1d(days_dna_c, days_rna_c)

            to_keep_dna_idx = numpy.asarray([numpy.where(days_dna_c == d)[0][0] for d in days_intersect_c])
            to_keep_rna_idx = numpy.asarray([numpy.where(days_rna_c == d)[0][0] for d in days_intersect_c])

            days_dna_c = days_dna_c[to_keep_dna_idx]
            days_rna_c = days_rna_c[to_keep_rna_idx]

            afd_dna_c = afd_dna_c[to_keep_dna_idx]
            afd_rna_c = afd_rna_c[to_keep_dna_idx]

            amp_dna_c = param_dict['amp_%s' % method]['DNA'][c]
            amp_rna_c = param_dict['amp_%s' % method]['RNA'][c]

            freq_dna_c = param_dict['freq_%s' % method]['DNA'][c]
            freq_rna_c = param_dict['freq_%s' % method]['RNA'][c]

            phase_dna_c = param_dict['phase_%s' % method]['DNA'][c]
            phase_rna_c = param_dict['phase_%s' % method]['RNA'][c]

            param_mean_dna_c = param_dict['param_mean_%s' % method]['DNA'][c]
            param_mean_rna_c = param_dict['param_mean_%s' % method]['RNA'][c]

            sigma_dna_c = param_dict['sigma_corrected']['DNA'][c]
            sigma_rna_c = param_dict['sigma_corrected']['DNA'][c]

            beta_dna_c = (2 - sigma_dna_c) / sigma_dna_c
            beta_rna_c = (2 - sigma_rna_c) / sigma_rna_c

            # species-specific constants J_i^s = psi(beta) - ln(beta) + ln(1 - sigma/2) + ln(K0)
            M_dna = (
                digamma(beta_dna_c)
                - numpy.log(beta_dna_c)
                + numpy.log(1 - sigma_dna_c / 2)
                + numpy.log(param_mean_dna_c)
            )
            M_rna = (
                digamma(beta_rna_c)
                - numpy.log(beta_rna_c)
                + numpy.log(1 - sigma_rna_c / 2)
                + numpy.log(param_mean_rna_c)
            )
            delta_M = M_rna - M_dna

            timescale_dna_c = 2 * numpy.pi / freq_dna_c
            timescale_rna_c = 2 * numpy.pi / freq_rna_c

            diff_afd_c = afd_rna_c - afd_dna_c

            # rescale AFD for sine calculation
            # rescaled_afd_dna_c = (afd_dna_c - numpy.log(param_mean_dna))/amp_dna
            # rescaled_afd_rna_c = (afd_rna_c - numpy.log(param_mean_rna))/amp_rna

            # diff_rescaled_afd_c = rescaled_afd_rna_c - rescaled_afd_dna_c

            days_range = numpy.linspace(min(days_dna_c), max(days_dna_c), 1000)
            # Sinusoidal envelopes
            K_dna = amp_dna_c * numpy.sin(2 * numpy.pi * days_range / timescale_dna_c + phase_dna_c)
            K_rna = amp_rna_c * numpy.sin(2 * numpy.pi * days_range / timescale_rna_c + phase_rna_c)

            expected_rna_dna = delta_M + K_rna - K_dna

            # rescaled_days_dna_c = (freq_dna*days_range) + phase_dna
            # rescaled_days_rna_c = (freq_rna*days_range) + phase_rna
            # sine_diff_prediction = 2*numpy.sin((rescaled_days_rna_c - rescaled_days_dna_c)/2)*numpy.cos((rescaled_days_rna_c + rescaled_days_dna_c)/2)

            ax.plot(
                days_range,
                expected_rna_dna,
                ls='-',
                lw=3,
                c=utils.dna_rna_color_dict['ratio'],
                zorder=2,
                label=r'$\left\langle \mathrm{ln} \, x_{i}(t) \right\rangle^{\mathrm{rRNA}} - \left\langle \mathrm{ln} \, x_{i}(t) \right\rangle^{\mathrm{rDNA}}$',
            )
            ax.scatter(days_rna_c, diff_afd_c, s=8, alpha=1, c=utils.dna_rna_color_dict['ratio'], zorder=1)
            ax.set_xlabel("Time (days)", fontsize=10)
            ax.set_ylabel("CLR-transformed " + utils.rescaled_label_clr_dict['ratio'], fontsize=10)
            # ax.set_title('ASV %d' % asv_count, fontsize=11)

            ax.set_title('ASV %d (%s)' % (asv_count + 1, taxonomy_dict[otu_labels[asv_count]]['family']), fontsize=11)

            # minor_days, major_days, major_labels
            ax.set_xlim([0, max(days_dna_c)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)
            # max_ = numpy.absolute(max(residuals))
            # ax.set_ylim([-1*max_, max_])

            if (chunk_idx == 0) and (c_idx == 0):
                ax.legend(loc='upper right', fontsize=8)

            asv_count += 1

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_clr_ratio_independent.png" % (
        config.analysis_directory
    )  # superseded in the SI by plot_time_vs_clr_ratio_si.py
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def plot_time_vs_env():

    """Plot environmental variables over time."""
    param_env_dict = load_param_env_dict()

    fig = plt.figure(figsize=(9, 9))
    fig.subplots_adjust(bottom=0.15)

    for nested_i_idx, nested_i in enumerate(env_variable_all_nested):

        for env_variable_j_idx, env_variable_j in enumerate(nested_i):

            ax = plt.subplot2grid((3, 3), (nested_i_idx, env_variable_j_idx), colspan=1)

            env_variable_array = numpy.asarray(
                [metadata_dict[s][env_variable_j] for s in samples[(sample_type == 'RNA')]]
            )
            # remove nans
            env_to_keep_idx = ~numpy.isnan(env_variable_array)
            env_variable_array_clean = env_variable_array[env_to_keep_idx]
            days_clean = days[env_to_keep_idx]

            env_variable_dict_idx = param_env_dict['env_variables_labels'].index(env_variable_j)

            ax.scatter(days_clean, env_variable_array_clean, s=5, alpha=1, zorder=2, c='k')
            # ax.set_yscale('log', basey=10)
            # ax.tick_params(axis='both', labelsize=7)

            days_range = numpy.linspace(min(days_clean), max(days_clean), 1000)

            # print(env_variable_j, numpy.pi*2/param_env_dict['freq_leastsq'][env_variable_dict_idx])

            sine_prediction = (
                param_env_dict['amp_leastsq'][env_variable_dict_idx]
                * numpy.sin(
                    param_env_dict['freq_leastsq'][env_variable_dict_idx] * days_range
                    + param_env_dict['phase_leastsq'][env_variable_dict_idx]
                )
                + param_env_dict['param_mean_leastsq'][env_variable_dict_idx]
            )
            ax.plot(days_range, sine_prediction, lw=2, ls='-', alpha=0.5, c='k', zorder=1, label='Sine function')

            ax.set_xlabel('Time (days)', fontsize=9)
            ax.set_ylabel(utils.env_variable_label_dict[env_variable_j], fontsize=9)

            ax.set_xlim([0, max(days_clean)])
            ax.set_xticks(minor_days, minor=True)
            ax.set_xticks(major_days, minor=False)
            ax.set_xticklabels(major_labels, minor=False, fontsize=7)
            ax.yaxis.set_tick_params(labelsize=7)
            ax.xaxis.set_tick_params(labelsize=7)

            if (env_variable_j_idx == 0) and (nested_i_idx == 0):
                ax.legend(loc='upper right', fontsize=7)

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%stime_vs_env.png" % (config.analysis_directory)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


def make_flat_file_for_gam():

    """Write the long-format table of abundances and environmental variables used by the GAM scripts."""
    param_otu_dict = pickle.load(open(param_otu_mle_dict_path, 'rb'))
    # param_env_dict = load_param_env_dict()

    metadata_dict, sample_meta_format_to_srr = utils.build_metadata_dict(return_srr_dict=True)
    srr_to_sample_meta_dict = dict(zip(sample_meta_format_to_srr.values(), sample_meta_format_to_srr.keys()))

    days_gam = [str(d) for d in param_otu_dict['data']['days']['DNA'][0]]
    # days = [str(d) for d in param_otu_dict['data']['days']['DNA'][0]]

    # days = numpy.asarray([metadata_dict[s]['day'] for s in samples[(sample_type=='RNA')]])

    day_of_year_gam = [str(day_of_year[numpy.where(days == d)[0][0]]) for d in days]
    # day_of_year = numpy.asarray([metadata_dict[s]['day_of_year'] for s in samples[(sample_type=='RNA')]])

    file_ = open('%sdata_for_gam.csv' % config.data_directory, 'w')
    sample_idx = [str(d) for d in list(range(len(days_gam)))]
    file_.write('sample_number,' + ",".join(sample_idx) + '\n')
    file_.write('days,' + ",".join(days_gam) + '\n')
    file_.write('day_of_year,' + ",".join(day_of_year_gam) + '\n')

    for otu_i_idx in range(len(param_otu_dict['otu_labels'])):

        afd_dna = numpy.asarray(param_otu_dict['data']['clr_afd']['DNA'][otu_i_idx])
        afd_rna = numpy.asarray(param_otu_dict['data']['clr_afd']['RNA'][otu_i_idx])

        otu_label_i = param_otu_dict['otu_labels'][otu_i_idx]

        file_.write('ASV_' + otu_label_i + '_dna,' + ",".join([str(d) for d in afd_dna]) + '\n')
        file_.write('ASV_' + otu_label_i + '_rna,' + ",".join([str(d) for d in afd_rna]) + '\n')
        file_.write('ASV_' + otu_label_i + '_rna_dna,' + ",".join([str(d) for d in (afd_rna - afd_dna)]) + '\n')

    # file
    # file_.write('clr_afd_otu1_dna,' + ",".join([str(d) for d in afd_dna]) + '\n')
    # file_.write('clr_afd_otu1_rna,' + ",".join([str(d) for d in afd_rna]) + '\n')
    # file_.write('clr_afd_otu1_rna_dna,' + ",".join([str(d) for d in (afd_rna - afd_dna)]) + '\n')
    #
    # p
    #
    for env_variable in utils.env_variable_all:
        env_variable_array = [str(metadata_dict[s][env_variable]) for s in samples[(sample_type == 'RNA')]]
        file_.write(env_variable + ',' + ",".join(env_variable_array) + '\n')

    file_.close()


def plot_summary_env_sine_params():

    """Plot the fitted sine parameters of the environmental variables."""
    fig = plt.figure(figsize=(12, 4))
    fig.subplots_adjust(bottom=0.15)

    ax_amp = plt.subplot2grid((1, 3), (0, 0), colspan=1)
    ax_time = plt.subplot2grid((1, 3), (0, 1), colspan=1)
    ax_phase = plt.subplot2grid((1, 3), (0, 2), colspan=1)

    param_env_dict = load_param_env_dict()

    # env_variable_all = utils.env_variable_all
    # env_variable_all.pop('air_temperature')

    env_variables_labels = [utils.env_variable_no_unit_label_dict[e] for e in param_env_dict['env_variables_labels']]
    y_axis_idx = numpy.asarray(range(len(env_variables_labels)))

    time_leastsq = (2 * numpy.pi) / (numpy.asarray(param_env_dict['freq_leastsq']))

    ax_amp.scatter(param_env_dict['amp_leastsq'], y_axis_idx, alpha=0.7, s=30, color='k')
    ax_time.scatter(time_leastsq, y_axis_idx, alpha=0.7, s=30, color='k')
    ax_phase.scatter(param_env_dict['phase_leastsq'], y_axis_idx, alpha=0.7, s=30, color='k')

    params_all = ['amp', 'freq', 'phase']

    ax_all = [ax_amp, ax_time, ax_phase]
    for ax_idx, ax_ in enumerate(ax_all):
        ax_.set_yticks(y_axis_idx)
        ax_.set_yticklabels(env_variables_labels, rotation=45, fontsize=6)
        ax_.set_xlabel(
            param_label_dict[params_all[ax_idx]] + ', ' + param_label_dict_latex[params_all[ax_idx]], fontsize=12
        )

    ax_time.axvline(x=365, ls=':', lw=2, c='k', label='Yearly')
    ax_time.legend(loc='lower right', fontsize=6)

    phase_ticks = [0, 0.5 * numpy.pi, numpy.pi, 1.5 * numpy.pi, 2 * numpy.pi]
    phase_tick_labels = [r'$0$', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$', r'$2\pi$']
    ax_phase.set_xticks(phase_ticks)
    ax_phase.set_xticklabels(phase_tick_labels)

    ax_phase.axvline(x=1.3587641577213279 * numpy.pi, ls=':', lw=2, c='k', label='Phototroph OTU phase')
    ax_phase.legend(loc='lower right', fontsize=6)

    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    fig_name = "%senv_sine_params.png" % (config.analysis_directory)
    fig.savefig(fig_name, format='png', bbox_inches="tight", pad_inches=0.4, dpi=600)
    plt.close()


if __name__ == "__main__":

    print("Running...")

    # Infer parameters
    _, _, s = utils.load_count_data()
    print(s[:3])
    # make_param_mle_otu_dict(n_bootstrap=1000)
    make_param_mle_otu_dict_fast(n_bootstrap=1000)
    # make_param_env_dict()

    #
    # plot_time_vs_abundance_clr(data_type='RNA')
    # plot_time_vs_abundance_clr(data_type='DNA')
    # plot_time_vs_clr_ratio()

    # param_dict = pickle.load(open(param_otu_mle_dict_path, 'rb'))

    # print(param_dict['data']['days']['DNA'])
    ##days = numpy.asarray(param_dict['data']['days']['DNA'][0])
    # delta_days = days[1:] - days[:-1]

    # print(numpy.mean(delta_days), numpy.std(delta_days))

    # make_flat_file_for_gam()

    # plot_time_vs_env()
    # plot_summary_env_sine_params()

    # dict_ =  load_param_env_dict()
    # doc_idx = dict_['env_variables_labels'].index('doc')
    ##temp_idx = dict_['env_variables_labels'].index('water_temp')
    # nitrogen_idx = dict_['env_variables_labels'].index('total_nitrogen')

    # timescale_doc = 2*numpy.pi/dict_['freq_leastsq'][doc_idx]
    # timescale_temp = 2*numpy.pi/dict_['freq_leastsq'][temp_idx]
    # timescale_nitrogen = 2*numpy.pi/dict_['freq_leastsq'][nitrogen_idx]

    # phase_doc = dict_['phase_leastsq'][doc_idx]
    # phase_temp = dict_['phase_leastsq'][temp_idx]
    # phase_nitrogen = dict_['phase_leastsq'][nitrogen_idx]
