"""
Rrerun the CLR-artifact and data-collapse simulations (SI Figs. S4-S6, S17) with the same fitter as
the data (sine_mle_fast). Writes data/param_oscillation_artifact_simulation_dict_newfit.pickle and
data/data_collapse_simulation_newfit.pickle; the original lmfit outputs are left untouched.
Parameters as in the original runs (simulation_utils.__main__).
Usage (from scripts/):  python run_simulations_newfit.py [osc|collapse|all]
"""

import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulation_utils as su

sd_log_carrying_capacity, n_asv, reads_per_sample, mean_log_carrying_capacity = 3, 1000, 100000, 0.001
n_sites = len(su.days)
which = sys.argv[1] if len(sys.argv) > 1 else 'all'
start_time = time.time()
if which in ('osc', 'all'):
    su.oscillation_artifact_simulation(
        mean_log_carrying_capacity, sd_log_carrying_capacity, n_asv, reads_per_sample, 'exp', [0.1, 0.3, 0.5], n_sites, focal_amp_all=[0, 0.5, 1, 1.5, 2], n_iter=10, clr_all_otus=False
    )
    print('oscillation_artifact_simulation done in %.0f s' % (time.time() - start_time), flush=True)
if which in ('collapse', 'all'):
    su.data_collapse_simulation(0.001, sd_log_carrying_capacity, n_asv, reads_per_sample, 'exp', 1, n_sites, n_iter=1)
    print('data_collapse_simulation done in %.0f s' % (time.time() - start_time), flush=True)
