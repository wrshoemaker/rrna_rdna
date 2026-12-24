#!/bin/bash
# =====================================================================================================================
# Rebuild every data object, analysis and figure of the revised submission, in dependency order.
#
#   bash scripts/run_everything.sh            (can be run from any directory)
#
# Data flow
#   corrected DADA2 sequence tables -> utils.load_count_data()
#   -> data/param_otu_mle_dict.pickle (oscillating-mean gamma fits of every ASV)
#   -> data/data_for_gam.csv, autocorrelation and cross-spectral dictionaries
#   -> revision analyses (scripts/revision/, outputs data/revision_*) and GAMs (R, outputs data/revision_gam/)
#   -> figure panels in analysis/ (the main figures are assembled by hand from the panels)
#
# Requirements
#   python and Rscript on your PATH: activate your conda environment first (e.g. conda activate py312),
#   or set CONDA_ENV=<name> to have this script activate it. R needs mgcv, gratia and ape.
#
# Switches (environment variables, 0 or 1)
#   SKIP_FITS=1     skip step 0 and the oscillation fits (hours with 1000 bootstraps); use when
#                   data/param_otu_mle_dict.pickle is current
#   SKIP_DATA=1     also skip the other data objects of step 1 (GAM flat file, autocorrelation, CPSD); implies SKIP_FITS
#   SKIP_SLOW=1     skip the long simulations (bootstraps, null and power simulations, simulated communities,
#                   GAM null models) and reuse their saved outputs in data/; fast analyses and all figures still run
#   FIGURES_ONLY=1  skip steps 0-3 and redraw the figures from the saved outputs
#
# Approximate run times on a laptop (4 cores) are noted for the slow steps. Steps that use random numbers have fixed
# seeds, so reruns reproduce the reported numbers up to Monte Carlo error.
# =====================================================================================================================

set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # scripts/
REPO="$(dirname "$SCRIPTS")"                                # repository root
DATA="$REPO/data"
REV="$SCRIPTS/revision"                                     # revision analyses
PICKLE="$DATA/param_otu_mle_dict.pickle"                    # oscillation fits, input of most revision analyses
cd "$SCRIPTS"

if [ -n "${CONDA_ENV:-}" ]; then
    source activate "$CONDA_ENV"
fi

SKIP_FITS="${SKIP_FITS:-0}"
SKIP_DATA="${SKIP_DATA:-0}"
SKIP_SLOW="${SKIP_SLOW:-0}"
FIGURES_ONLY="${FIGURES_ONLY:-0}"
if [ "$FIGURES_ONLY" = 1 ]; then
    SKIP_DATA=1
fi
if [ "$SKIP_DATA" = 1 ]; then
    SKIP_FITS=1
fi


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------
# Print a command, then run it.
run() {
    echo
    echo ">>> $*"
    "$@"
}

# Run a line of Python code (used to call one function of a module).
python_code() {
    echo
    echo ">>> python -c \"$1\""
    python -c "$1"
}

# Run a slow command, unless SKIP_SLOW=1.
run_slow() {
    if [ "$SKIP_SLOW" = 1 ]; then
        echo
        echo "--- skipped (SKIP_SLOW=1): $*"
    else
        run "$@"
    fi
}

# Delete the output files of a script that appends to them (resumable scripts), so a full run starts from empty files.
# Nothing is deleted with SKIP_SLOW=1, because the saved outputs are reused.
clear_outputs() {
    if [ "$SKIP_SLOW" != 1 ]; then
        rm -f "$@"
    fi
}

# Run a command from scripts/revision/ (normal and slow).
revision() {
    (cd "$REV" && run "$@")
}
revision_slow() {
    (cd "$REV" && run_slow "$@")
}

# Run an R script of scripts/revision/gam/ with the working directory data/revision_gam/ (normal and slow).
gam() {
    (cd "$DATA/revision_gam" && run Rscript "$REV/gam/$1")
}
gam_slow() {
    (cd "$DATA/revision_gam" && run_slow Rscript "$REV/gam/$1" "${@:2}")
}


if [ "$FIGURES_ONLY" != 1 ]; then

# =====================================================================================================================
# 0. Corrected sample labels of the DADA2 sequence tables
#    (dada2.R and dada2_rna.R originally mislabeled every sample; see fix_seqtab_labels.py)
# =====================================================================================================================
if [ "$SKIP_FITS" != 1 ]; then
    run python fix_seqtab_labels.py "$DATA"
fi


# =====================================================================================================================
# 1. Data objects (order matters: later steps load earlier outputs)
# =====================================================================================================================
# Oscillating-mean gamma fits and likelihood-ratio bootstrap of every ASV -> data/param_otu_mle_dict.pickle
if [ "$SKIP_FITS" != 1 ]; then
    python_code "import sine_parameter_utils as m; m.make_param_mle_otu_dict_fast(n_bootstrap=1000)"
fi

if [ "$SKIP_DATA" != 1 ]; then
    # Flat file for the GAMs -> data/data_for_gam.csv
    python_code "import sine_parameter_utils as m; m.make_flat_file_for_gam()"
    # Autocorrelations -> data/autocorrelation_dict.pickle
    python_code "import plot_autocorrelation_otu as m; m.make_autocorrelation_dict()"
    # Cross-spectral lag with phase-randomized null -> data/cpsd_dict.pickle (positive lag: rRNA leads rDNA)
    python_code "import plot_cpsd_lag as m; m.make_cpsd_dict(n_null=10000)"
fi

# Derived inputs -> data/revision_gam/data_for_gam_small.csv, data/revision_gam/omega.csv,
#                   data/revision_copy_number_points.tsv
revision python r0_prepare_inputs.py inputs

# Simulated communities analyzed with the same fitter as the data (Figs. S4-S6, S15)
#   -> data/param_oscillation_artifact_simulation_dict_newfit.pickle, data/data_collapse_simulation_newfit.pickle (hours)
run_slow python run_simulations_newfit.py all


# =====================================================================================================================
# 2. GAM sensitivity analyses (R)
# =====================================================================================================================
# Original analysis -> data/gam_results/
(cd "$REPO" && run Rscript scripts/compare_gam_analysis.R)

# Revision GAMs (scripts/revision/gam/, shared functions in gam_core.R), run in data/revision_gam/
gam r3a_observed.R                   # joint GAM sensitivities                       -> sens_observed_corrected.csv
gam r3b_concurvity.R                 # concurvity diagnostics (Table S3)
gam r3c_one_at_a_time.R              # one environmental predictor at a time         -> sens_one_at_a_time.csv
gam r3d_omega_gam.R                  # GAM of the CLR reference term Omega(t) (Fig. S26)
gam r3e_mvn.R                        # bivariate Gaussian GAM of rRNA and rDNA       -> sens_mvn.csv
gam_slow r3f_robustness.R            # reference without ASV 1, PCA axes, shift null -> sens_ref_excl_asv1.csv,
                                     #                                                  sens_pca.csv, shift_null.csv
gam r3g_trophic_axis.R               # trophic-state axis                            -> sens_trophic.csv
gam_slow r3h_shift_null_99.R         # circular-shift null, 99 shifts                -> shift_null_99.csv (hours)
gam_slow r3i_env_shift_null.R        # environment-shift null, 39 shifts             -> env_shift_null*.csv (hours)
gam r3j_basis_dimension.R            # k-check and doubled basis dimension           -> kcheck_single.csv, sens_joint_k10.csv
gam_slow r3k_shift_null_std.R        # SD-scaled sensitivities with the shift null   -> sens_dna_std.csv,
                                     #                                                  shift_null_std_long.csv (hours)
gam_slow r3l_env_shift_null_std.R 2  # environment-shift null of the SD-scaled rRNA contrast (Fig. 5d)
                                     #                                               -> env_shift_null_std_long.csv
                                     #                                                  (~10 min on 2 cores)


# =====================================================================================================================
# 3. Revision analyses (scripts/revision/, outputs data/revision_*)
# =====================================================================================================================
# --- Seasonality and oscillation timescales --------------------------------------------------------------------------
revision python r1_fits_and_phase.py                     # phase differences, circular statistics (text)

clear_outputs "$DATA/revision_shared_period_lag.jsonl"
revision_slow python r1b_shared_period_lag.py 0 21       # rRNA-rDNA lag at a shared period -> revision_shared_period_lag.jsonl
revision python r1b_shared_period_lag.py summary

revision python r1c_lag_alt_reference.py "$PICKLE" "$DATA/revision_lag_alt_reference.json"   # lag, other CLR references

clear_outputs "$DATA/revision_tau_profile.jsonl"
revision_slow python r4b_tau_profile.py 0 21             # profile likelihood of tau (Fig. S17) -> revision_tau_profile.jsonl
revision python r4b_tau_profile.py summary               #   (~1 h)

clear_outputs "$DATA/revision_tau_ar1_boot.jsonl"
revision_slow python r4k_tau_ar1_bootstrap.py 0 21 1000  # AR(1) parametric bootstrap of tau -> revision_tau_ar1_boot.jsonl
revision python r4k_tau_ar1_bootstrap.py summary         #   (hours)

# Likelihood-ratio test against AR(1) nulls (Fig. S18)
clear_outputs "$DATA/revision_lrt_ar1.jsonl" "$DATA/revision_lrt_ar1_const.jsonl" "$DATA/revision_lrt_ar1_const_hires.jsonl"
revision_slow python r4c_lrt_ar1.py "$PICKLE" 200 "$DATA/revision_lrt_ar1.jsonl"                # AR(1) about the fitted
                                                                                                #   sine (~80 min)
revision_slow python r4f_lrt_ar1_const.py "$PICKLE" 200 "$DATA/revision_lrt_ar1_const.jsonl"    # calibrated AR(1) null
                                                                                                #   (~80 min)
revision_slow python r4g_lrt_ar1_const_hires.py "$PICKLE" "$DATA/revision_lrt_ar1_const.jsonl" 1000 \
    "$DATA/revision_lrt_ar1_const_hires.jsonl"                                                  # 1000 replicates where
                                                                                                #   P < 0.15
revision python r0_prepare_inputs.py lrt                 # merge, BH correction -> revision_lrt_ar1_calibrated.jsonl

# Size and power of the calibrated test
clear_outputs "$DATA/revision_ar1_size.jsonl"
revision_slow python r4e_ar1_size.py "$PICKLE" 0.6 40 100 1 "$DATA/revision_ar1_size.jsonl"
revision_slow python r4e_ar1_size.py "$PICKLE" 0.75 40 100 2 "$DATA/revision_ar1_size.jsonl"
revision_slow python r4h_ar1_power.py "$PICKLE" grid 30 100 1 "$DATA/revision_ar1_power_grid.jsonl"
revision_slow python r4h_ar1_power.py "$PICKLE" observed 5 100 2 "$DATA/revision_ar1_power_observed.jsonl"

# Fitted periods without seasonality (Fig. S19)
clear_outputs "$DATA/revision_null_tau.jsonl"
revision_slow python r9_community_seasonality.py sim 200     # AR(1) null, resumable (hours) -> revision_null_tau.jsonl
revision python r9_community_seasonality.py summary          # -> revision_community_seasonality.json

revision python r10_fig2_annual_subset.py                    # Fig. 2 on the clearly seasonal subsets
                                                             #   -> revision_fig2_subsets.json
revision_slow python r11_harmonics.py "$PICKLE" 1000 "$DATA/revision_harmonics.json"           # annual + semi-annual
revision_slow python r6_beta_validation.py "$PICKLE" "$DATA/revision_beta_validation.json"     # recovery of sigma, A,
                                                                                               #   tau (Fig. S16; ~4 min)

# --- Does rRNA lead rDNA? --------------------------------------------------------------------------------------------
revision python r8_ou_residuals.py               # OU correlation times of the fluctuations (Fig. S13; used by r7 and
                                                 #   r12) -> revision_ou_residuals.json
revision python r2a_sign_test.py                 # sign convention of the cross-spectral lag
revision_slow python r2b_cpsd_redo.py 10000      # cross-spectral lag, multivariate surrogates (Fig. S25)
                                                 #   -> revision_cpsd_redo.json

# Detectability of a lead of L days in simulated data (Fig. 4c; hours)
LAG_ARGS=("$PICKLE" "$DATA/revision_shared_period_lag.jsonl")
DETECT_SHARED="$DATA/revision_lag_detectability_shared.jsonl"
DETECT_PERASV="$DATA/revision_lag_detectability_perasv.jsonl"
DETECT_SPLIT="$DATA/revision_lag_detectability_split.jsonl"
clear_outputs "$DETECT_SHARED" "$DETECT_PERASV" "$DETECT_SPLIT"
# OU noise with a 13-day correlation time for every ASV
for L in 0 2.5 5 7.5; do
    revision_slow python r7_lag_detectability.py "${LAG_ARGS[@]}" "$L" 100 7 "$DETECT_SHARED"
done
revision_slow python r7_lag_detectability.py "${LAG_ARGS[@]}" 10 20 7 "$DETECT_SHARED"
# each ASV's own correlation times (from r8)
for L in 0 2.5 5 7.5; do
    THETA_FILE="$DATA/revision_ou_residuals.json" \
        revision_slow python r7_lag_detectability.py "${LAG_ARGS[@]}" "$L" 100 8 "$DETECT_PERASV"
done
THETA_FILE="$DATA/revision_ou_residuals.json" \
    revision_slow python r7_lag_detectability.py "${LAG_ARGS[@]}" 10 20 8 "$DETECT_PERASV"
# shared and ASV-specific noise split
THETA_FILE="$DATA/revision_ou_residuals.json" NOISE_SPLIT=1 \
    revision_slow python r7_lag_detectability.py "${LAG_ARGS[@]}" 0 20 9 "$DETECT_SPLIT"

# --- rRNA:rDNA -------------------------------------------------------------------------------------------------------
revision python r4d_independence.py                   # rRNA-rDNA fluctuation correlation, Var(phi)
                                                      #   -> revision_independence.json
revision python r4j_phi_distribution.py               # constant-mean version of the Fig. 3f prediction (SI Eqs. S30-S32)
                                                      #   -> revision_phi_distribution.json
revision python r4l_phi_distribution_oscillating.py   # rRNA:rDNA predicted from the oscillating-mean fits (Fig. 3f)
                                                      #   -> revision_phi_distribution_oscillating.json
revision python r4m_ratio_extra_predictions.py        # seasonal amplitude of rRNA:rDNA (Fig. 3g)
                                                      #   -> revision_ratio_extra_predictions.json
revision python r12_ratio_information.py              # does rRNA:rDNA predict future rDNA? null-model test (Fig. S14)
revision_slow python r13_ratio_information_power.py --part all   # horizons and power (fixed and refitted null; ~30 min)
revision python r15_ratio_time_reversal.py --part observed       # time-reversal test (Fig. S14; uses r14)
revision_slow python r15_ratio_time_reversal.py --part power     # its power

# --- Copy number -----------------------------------------------------------------------------------------------------
revision python r4a_copy_number.py                    # least-squares fit and robustness (Fig. 4b, text)
# Phylogenetic regression with Pagel's lambda (Fig. 4b caption, Fig. S23) -> data/revision_pgls_copy_number.log
(
    cd "$REPO"
    echo
    echo ">>> Rscript r4i_pgls_copy_number.R > data/revision_pgls_copy_number.log"
    Rscript scripts/revision/r4i_pgls_copy_number.R \
        data/asv_w_outgroup_aligned_clean.fna.raxml.bestTree \
        data/revision_copy_number_points.tsv \
        > data/revision_pgls_copy_number.log
    cat data/revision_pgls_copy_number.log
)

# --- Per-ASV table ---------------------------------------------------------------------------------------------------
revision python r5_asv_table.py                       # -> revision_table_S_asv.tsv

fi  # FIGURES_ONLY


# =====================================================================================================================
# 4. Figures (written to analysis/)
# =====================================================================================================================
# --- Main figures: panels, assembled by hand into the fig*_formatted.png files ---------------------------------------
run python plot_fig_1.py                          # Fig. 1
run python plot_revision_main_panels.py 2 5       # Figs. 2a-c and 5a-b
run python plot_fig3_revised.py                   # Fig. 3b-h (panel a: fig3a_model.tex, compiled with xelatex)
run python plot_fig4_revised.py                   # Fig. 4b-c panels (panel a: LaTeX)
run python plot_gam_sensitivity_nulls_si.py       # Fig. 5c-d: sensitivity contrasts with their nulls

# --- Supporting Information figures ----------------------------------------------------------------------------------
run python plot_macroeco_summary.py               # Fig. S1
run python plot_n_reads.py                        # Fig. S2
run python plot_compare_rna_dna_macroeco.py       # Fig. S3
run python plot_clr_vs_rel_abund_comparison.py    # Fig. S4 (clr_vs_rel_abund_comparison; formatted by hand)
run python plot_oscillation_sim_results.py        # Fig. S5
run python plot_oscillation_sim_phase_results.py  # Fig. S6
run python plot_time_vs_day.py                    # Fig. S7
run python plot_mean_vs_var_by_occupancy.py       # Fig. S8
run python plot_time_vs_abundance_clr_DNA.py      # Fig. S9
run python plot_time_vs_abundance_clr_RNA.py      # Fig. S10
run python plot_autocorrelation_otu_DNA.py        # Fig. S11
run python plot_autocorrelation_otu_RNA.py        # Fig. S12
run python plot_ou_residuals_si.py                # Fig. S13
run python plot_ratio_information_si.py           # Fig. S14
run python plot_data_collapse_simulation.py       # Fig. S15
run python plot_beta_validation_si.py             # Fig. S16
run python plot_tau_profile_si.py                 # Fig. S17
run python plot_lrt_all_otus.py                   # Fig. S18
run python plot_si_extra_nulls.py                 # Figs. S19 (period_null) and S27 (sensitivity_circular_shift_null)
run python plot_phylo_dist_vs_sine_params.py      # Fig. S20
run python plot_time_vs_clr_ratio_si.py           # Fig. S21
run python plot_autocorrelation_otu_ratio_si.py   # Fig. S22
run python plot_copy_number_robustness.py         # Fig. S23
run python plot_copy_number_vs_rna_dna_ratio_k.py # Fig. S24
run python plot_cpsd_si.py                        # Fig. S25 (cpsd_lag)
run python plot_omega_si.py                       # Fig. S26
run python plot_phylo_dist_vs_asv_gradient.py     # Fig. S28

# --- Figures not in the manuscript (kept for reference) --------------------------------------------------------------
run python plot_ratio_extra_predictions.py        # seasonal amplitude and out-of-sample predictions of rRNA:rDNA
run python plot_theory.py                         # earlier model panel (copy_num_vs_ratio_theory.png)

echo
echo "Done."
