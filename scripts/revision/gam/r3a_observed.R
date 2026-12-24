# Observed GAM sensitivities (corrected data): joint three-response GAM per ASV (rDNA, rRNA, rRNA:rDNA),
# sensitivity index mean |f'| per predictor, and the paired comparison of rRNA and rRNA:rDNA against rDNA.
# Output: sens_observed_corrected.csv.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df)
cat(length(ids), "ASVs,", nrow(df), "samples\n")
t0 <- Sys.time()
sens <- list()
dev <- c()
for (id in ids) {
  dl <- make_long(df, id)
  m <- fit_joint(dl)
  sens[[id]] <- sensitivity_joint(m, dl, id)
  dev[id] <- summary(m)$dev.expl
}
sens <- do.call(rbind, sens)
cat(sprintf("fitting time: %.0f s; deviance explained %.2f-%.2f (mean %.2f)\n",
            as.numeric(difftime(Sys.time(), t0, units = "secs")), min(dev), max(dev), mean(dev)))
write.csv(sens, "sens_observed_corrected.csv", row.names = FALSE)
res <- summarise_sensitivity(sens)
print(res[order(res$comparison, res$predictor), ], digits = 3, row.names = FALSE)
cat("\nrna_dna > dna significant (BH<0.05):", sum(res$comparison == "rna_dna_vs_dna" & res$p_bh < 0.05 & res$median_diff > 0), "/ 9\n")
cat("rna vs dna significant (BH<0.05):", sum(res$comparison == "rna_vs_dna" & res$p_bh < 0.05), "/ 9\n")
