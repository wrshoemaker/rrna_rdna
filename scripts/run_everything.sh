#!/bin/bash
# Rebuild all data objects and manuscript figures, in dependency order.
# Run from anywhere:  bash scripts/run_everything.sh
#
# Data flow: corrected seqtabs -> utils.load_count_data()
#   -> param_otu_mle_dict.pickle (sine fits) -> data_for_gam.csv, autocorrelation/cpsd dicts
#   -> GAMs (R) -> figures.
# Every step that depends on sample labels or timing is rerun here.

set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$SCRIPTS")"
cd "$SCRIPTS"

# activate conda environment
source activate Py38

run() { echo; echo ">>> $*"; "$@"; }
py()  { echo; echo ">>> python -c \"$1\""; python -c "$1"; }


# ---------------------------------------------------------------------------
# 0. Corrected sample labels for the dada2 sequence tables
#    (dada2.R / dada2_rna.R originally mislabeled every sample; see fix_seqtab_labels.py)
# ---------------------------------------------------------------------------
run python fix_seqtab_labels.py "$REPO/data"


# ---------------------------------------------------------------------------
# 1. Data objects (order matters: later steps load earlier outputs)
# ---------------------------------------------------------------------------
# Sine/gamma MLE fits + LRT bootstrap -> data/param_otu_mle_dict.pickle  (slow)
py "import sine_parameter_utils as m; m.make_param_mle_otu_dict(n_bootstrap=1000)"

# Flat file for the GAMs -> data/data_for_gam.csv
py "import sine_parameter_utils as m; m.make_flat_file_for_gam()"

# Autocorrelation -> data/autocorrelation_dict.pickle
py "import plot_autocorrelation_otu as m; m.make_autocorrelation_dict()"

# Cross-spectral lag + phase-randomised null -> data/cpsd_dict.pickle
py "import plot_cpsd_lag as m; m.make_cpsd_dict(n_null=10000)"


# ---------------------------------------------------------------------------
# 2. GAM sensitivity analysis (R) -> data/gam_results/
# ---------------------------------------------------------------------------
(cd "$REPO" && run Rscript scripts/compare_gam_analysis.R)


# ---------------------------------------------------------------------------
# 3. Figures (written to analysis/; *_formatted.png panels are assembled by hand)
# ---------------------------------------------------------------------------
# Main figures
run python plot_fig_1.py                       # Fig. 1 panels
run python plot_fig_2.py                       # Fig. 2 panels
run python plot_fig_3.py                       # Fig. 3 panels, Fig. S16 (unit_circle)
run python plot_theory.py                      # Fig. 4 model panels
py "import plot_copy_number_vs_rna_dna_ratio as m; m.make_plot(use_carrying_capacity=False); m.make_plot(use_carrying_capacity=True)"   # Fig. 4b, Fig. S19
py "import plot_cpsd_lag as m; m.plot_cpsd_lag(); m.plot_cpsd_lag_global()"                                                          # Fig. S20, Fig. 4c
run python plot_time_vs_env_and_gam_sensitivity.py   # Fig. 5 (also writes gam_results/sig_preds_rna_dna.csv)

# Supplemental figures
run python plot_macroeco_summary.py            # Fig. S1
run python plot_n_reads.py                     # Fig. S2
run python plot_compare_rna_dna_macroeco.py    # Fig. S3
run python plot_time_vs_day.py                 # Fig. S7
run python plot_mean_vs_var_by_occupancy.py    # Fig. S8
py "import sine_parameter_utils as m; m.plot_time_vs_abundance_clr(data_type='DNA'); m.plot_time_vs_abundance_clr(data_type='RNA'); m.plot_time_vs_clr_ratio()"   # Figs. S9, S10, S17
run python plot_lrt_all_otus.py                # Fig. S11
py "import plot_autocorrelation_otu as m; m.plot_autocorrelation_otu('DNA'); m.plot_autocorrelation_otu('RNA'); m.plot_autocorrelation_ratio_otu(cov=False)"  # Figs. S12, S13, S18
run python plot_phylo_dist_vs_sine_params.py   # Fig. S15
run python plot_phylo_dist_vs_asv_gradient.py  # Fig. S21


# ---------------------------------------------------------------------------
# 4. Not affected by the sample-label error (simulations, environment-only fits,
#    phylogeny). Uncomment to rebuild from scratch.
# ---------------------------------------------------------------------------
# run python simulation_utils.py                 # Figs. S5, S6 (+ simulation pickles)
# run python plot_clr_vs_rel_abund_comparison.py # Fig. S4
# run python plot_data_collapse_simulation.py    # Fig. S14
# py "import sine_parameter_utils as m; m.make_param_env_dict()"   # data/param_env_dict.pickle

echo; echo "Done."
