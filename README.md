# rrna_rdna

Code and processed data for

> Shoemaker W.R., Dal Bello M., Grilli J. *Leveraging rDNA and rRNA dynamics to investigate the link between ecology and physiology in a freshwater microbial community.*

The study reanalyzes a weekly, 2.4-year timeseries of paired 16S rRNA gene (rDNA) and 16S rRNA transcript (rRNA) amplicon data from a freshwater reservoir (Wisnoski & Lennon 2021). Each ASV is modeled as a gamma distribution, the stationary distribution of the Stochastic Logistic Model, with a seasonally oscillating mean. From these fits the scripts predict rRNA:rDNA, test a physiological model coupling rRNA and rDNA through growth, and compare the sensitivity of rDNA, rRNA and rRNA:rDNA to environmental variables with generalized additive models (GAMs).

Archived version: Zenodo, DOI [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX).

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | Analysis and plotting code (Python and R). `config.py` sets the data and output folders. |
| `scripts/revision/` | Analyses added in revision (`r*.py`), shared helpers (`cpsd_common.py`) and the phylogenetic regression (`r4i_pgls_copy_number.R`). |
| `scripts/revision/gam/` | GAM sensitivity analyses (R, mgcv); shared functions in `gam_core.R`. |
| `data/` | Sequence tables, metadata, phylogeny and every intermediate result (pickles, JSON, CSV). Files written by the revision analyses start with `revision_`. |
| `data/revision_gam/` | Inputs and outputs of the revision GAMs. |
| `data/gam_results/` | Outputs of the original GAM analysis (`compare_gam_analysis.R`). |
| `analysis/` | Figures and figure panels (PNG). |

## Requirements

**Python** (3.10 or later; developed with 3.12): numpy, scipy, matplotlib, pandas, statsmodels, lmfit, joblib, sympy, Pillow.

**R** (4.3 or later): mgcv, gratia, ape, nlme, dplyr, tidyr, ggplot2, data.table. Reprocessing the raw reads also needs dada2 (1.26); the phylogenetic-signal checks (`blomberg_k*.R`) need picante.

`environment.yml` records an older Python 3.8 environment and is kept for reference.

**Paths.** `scripts/config.py` expects the repository at `~/GitHub/rrna_rdna`. If it is elsewhere, edit `data_directory` and `analysis_directory` in that file.

## From raw reads to sequence tables

The raw reads are on the SRA (accessions in `data/SRR_Acc_List.txt`, metadata in `data/sra_metadata_annotated.csv`).

1. `scripts/download_srr.sh` downloads the reads.
2. `scripts/dada2.R` (rDNA) and `scripts/dada2_rna.R` (rRNA) infer ASVs and write the sequence tables to `data/dada2/`.
3. `scripts/fix_seqtab_labels.py` assigns the correct sample names to the sequence tables. The dada2 scripts originally labeled every sample incorrectly; this step corrects them.

The corrected sequence tables are included, so this part can be skipped.

## Reproducing the analyses and figures

```bash
bash scripts/run_everything.sh
```

The script runs every step in dependency order: data objects, GAMs, revision analyses, then figures. Steps with random numbers use fixed seeds. Switches, set as environment variables:

| Switch | Effect |
|---|---|
| `SKIP_FITS=1` | Reuse `data/param_otu_mle_dict.pickle` (the oscillation fits; hours with 1000 bootstraps). |
| `SKIP_DATA=1` | Also reuse the other data objects (GAM input table, autocorrelation and cross-spectral dictionaries). |
| `SKIP_SLOW=1` | Reuse the saved outputs of the long simulations (bootstraps, null and power simulations, GAM nulls); fast analyses and all figures still run. |
| `FIGURES_ONLY=1` | Only redraw the figures from the saved outputs. |
| `CONDA_ENV=<name>` | Activate this conda environment first. |

For example, `SKIP_SLOW=1 bash scripts/run_everything.sh` reruns everything except the slow simulations. The script lists, for each step, what it writes and roughly how long it takes.

## Figures

Main-text figures are assembled from the panels in `analysis/`.

| Figure | Script(s) |
|---|---|
| Fig. 1 | `plot_fig_1.py` |
| Fig. 2 | `plot_revision_main_panels.py 2` |
| Fig. 3 | `plot_fig3_revised.py` (panel a: `fig3a_model.tex`) |
| Fig. 4 | `plot_fig4_revised.py` (panel a typeset in LaTeX) |
| Fig. 5 | `plot_revision_main_panels.py 5`, `plot_gam_sensitivity_nulls_si.py` (panels c, d) |

| SI figure | Script | SI figure | Script |
|---|---|---|---|
| S1 | `plot_macroeco_summary.py` | S15 | `plot_data_collapse_simulation.py` |
| S2 | `plot_n_reads.py` | S16 | `plot_beta_validation_si.py` |
| S3 | `plot_compare_rna_dna_macroeco.py` | S17 | `plot_tau_profile_si.py` |
| S4 | `plot_clr_vs_rel_abund_comparison.py` | S18 | `plot_lrt_all_otus.py` |
| S5 | `plot_oscillation_sim_results.py` | S19 | `plot_si_extra_nulls.py` |
| S6 | `plot_oscillation_sim_phase_results.py` | S20 | `plot_phylo_dist_vs_sine_params.py` |
| S7 | `plot_time_vs_day.py` | S21 | `plot_time_vs_clr_ratio_si.py` |
| S8 | `plot_mean_vs_var_by_occupancy.py` | S22 | `plot_autocorrelation_otu_ratio_si.py` |
| S9 | `plot_time_vs_abundance_clr_DNA.py` | S23 | `plot_copy_number_robustness.py` |
| S10 | `plot_time_vs_abundance_clr_RNA.py` | S24 | `plot_copy_number_vs_rna_dna_ratio_k.py` |
| S11 | `plot_autocorrelation_otu_DNA.py` | S25 | `plot_cpsd_si.py` |
| S12 | `plot_autocorrelation_otu_RNA.py` | S26 | `plot_omega_si.py` |
| S13 | `plot_ou_residuals_si.py` | S27 | `plot_si_extra_nulls.py` |
| S14 | `plot_ratio_information_si.py` | S28 | `plot_phylo_dist_vs_asv_gradient.py` |

## Main analyses

| Topic | Code | Main outputs |
|---|---|---|
| Oscillating-mean gamma fits and bootstrap test | `sine_parameter_utils.py`, `sine_mle_fast.py` | `data/param_otu_mle_dict.pickle` |
| Profile likelihood and AR(1) bootstrap of the oscillation timescale | `revision/r4b_tau_profile.py`, `revision/r4k_tau_ar1_bootstrap.py` | `data/revision_tau_profile.jsonl`, `data/revision_tau_ar1_boot.jsonl` |
| Test of the oscillation against autocorrelated (AR(1)) fluctuations; size and power | `revision/r4c`, `r4e`–`r4h` | `data/revision_lrt_ar1_*.jsonl`, `data/revision_ar1_*.jsonl` |
| Fitted periods without seasonality; calendar harmonics | `revision/r9_community_seasonality.py`, `revision/r11_harmonics.py` | `data/revision_null_tau.jsonl`, `data/revision_harmonics.json` |
| rRNA–rDNA lag at a shared period, and how large a lead could be detected | `revision/r1b_shared_period_lag.py`, `revision/r7_lag_detectability.py` | `data/revision_shared_period_lag.jsonl`, `data/revision_lag_detectability_*.jsonl` |
| Cross-spectral lag | `revision/r2b_cpsd_redo.py` | `data/revision_cpsd_redo.json` |
| Dependence between rRNA and rDNA; predictions for rRNA:rDNA | `revision/r4d`, `r4l`, `r4m`, `r8_ou_residuals.py` | `data/revision_independence.json`, `data/revision_phi_distribution_oscillating.json`, `data/revision_ratio_extra_predictions.json`, `data/revision_ou_residuals.json` |
| Does rRNA:rDNA predict future rDNA? (time-reversal test and its power) | `revision/r12`–`r15` | `data/revision_ratio_information*.json`, `data/revision_ratio_time_reversal.json` |
| Copy number vs. time-averaged rRNA:rDNA (least squares, phylogenetic regression) | `revision/r4a_copy_number.py`, `revision/r4i_pgls_copy_number.R` | `data/revision_copy_number_points.tsv`, `data/revision_pgls_copy_number.log` |
| GAM sensitivity analyses and their null distributions | `compare_gam_analysis.R`, `revision/gam/r3*.R` | `data/gam_results/`, `data/revision_gam/` |

Every script starts with a short description of what it does and what it writes.

## License

GNU General Public License v3.0.
