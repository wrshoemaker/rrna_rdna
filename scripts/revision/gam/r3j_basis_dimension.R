# Basis-dimension checks for the sensitivity GAMs (corrected data).
# (A) mgcv::k.check on the joint (stacked) models is not interpretable: rRNA, rDNA and rRNA:rDNA share covariate values
#     at each sample and their residuals are strongly correlated (median 0.83), so neighbouring residuals in covariate
#     space are the same sample's other responses and the k-index falls below 1 for nearly every smooth.
#     We therefore run k.check on single-response models (one per ASV x data type), same terms.
# (B) Direct test: refit the joint models with the basis dimension of every environmental smooth doubled (k = 5 -> 10)
#     and the trend term doubled (k = 10 -> 20), recompute the sensitivity index and the scaled contrasts.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
set.seed(20261029)
df <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df)

# Separate single-response GAMs (k.check is interpretable for these), with basis dimensions k_env and k_days.
single <- function(d, k_env = 5, k_days = 10) {
  f <- as.formula(paste("y ~", paste(sprintf("s(%s, k = %d)", ENV, k_env), collapse = " + "),
                        sprintf("+ s(day_of_year, k = 12, bs = 'cc') + s(days, k = %d)", k_days)))
  gam(f, data = d, method = "REML")
}
cat("(A) k.check on single-response models\n")
kc_all <- list()
for (id in ids) for (dt in c("dna", "rna", "rna_dna")) {
  d <- df[, ALL]
  d$y <- df[[paste0(id, "_", dt)]]
  m <- single(d)
  kc <- mgcv::k.check(m)
  kc_all[[paste(id, dt)]] <- data.frame(asv_id = id, dtype = dt, term = rownames(kc),
                                        k_index = kc[, "k-index"], p = kc[, "p-value"],
                                        edf = kc[, "edf"], kprime = kc[, "k'"])
}
kc <- do.call(rbind, kc_all)
write.csv(kc, "kcheck_single.csv", row.names = FALSE)
f <- kc[kc$k_index < 1 & kc$p < 0.05, ]
cat(sprintf("failing smooths: %d of %d (%d models)\n", nrow(f), nrow(kc), length(kc_all)))
print(table(f$term))
cat(sprintf("edf/k' > 0.9 for %d of %d environmental smooths\n",
            sum(kc$edf / kc$kprime > 0.9 & kc$term %in% sprintf("s(%s)", ENV)),
            sum(kc$term %in% sprintf("s(%s)", ENV))))

cat("\n(B) joint models with doubled basis dimension\n")

# Joint three-response GAM with basis dimensions k_env (environmental smooths) and k_days (trend).
fit_joint_k <- function(dl, k_env = 10, k_days = 20) {
  f <- as.formula(paste("y ~ dtype +", paste(sprintf("s(%s, k = %d, by = dtype)", ENV, k_env), collapse = " + "),
                        sprintf("+ s(day_of_year, k = 12, bs = 'cc', by = dtype) + s(days, k = %d, bs = 'tp', by = dtype)", k_days)))
  gam(f, data = dl, method = "REML")
}
sens <- list()
dev <- c()
for (id in ids) {
  dl <- make_long(df, id)
  m <- fit_joint_k(dl)
  sens[[id]] <- sensitivity_joint(m, dl, id)
  dev[id] <- summary(m)$dev.expl
  cat(id, "")
}
sens <- do.call(rbind, sens)
write.csv(sens, "sens_joint_k10.csv", row.names = FALSE)
cat(sprintf("\ndeviance explained %.3f-%.3f (mean %.3f)\n", min(dev), max(dev), mean(dev)))
r10 <- summarise_sensitivity(sens)
r5 <- summarise_sensitivity(read.csv("sens_observed_corrected.csv"))
cmp <- merge(r5, r10, by = c("predictor", "comparison"), suffixes = c("_k5", "_k10"))
print(cmp[order(cmp$comparison, cmp$predictor),
          c("predictor", "comparison", "scaled_diff_k5", "p_bh_k5", "scaled_diff_k10", "p_bh_k10")],
      digits = 3, row.names = FALSE)
