# Reviewer A-E3 robustness: one environmental predictor at a time (plus the long-term trend),
# same joint three-response structure and sensitivity index as the full model.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df)
sens <- list()
for (pred in ENV) for (id in ids) {
  dl <- make_long(df, id)
  f <- as.formula(sprintf("y ~ dtype + s(%s, k = 5, by = dtype) + s(days, k = 10, by = dtype)", pred))
  m <- gam(f, data = dl, method = "REML")
  for (dt in c("dna", "rna", "rna_dna")) {
    d <- term_derivative(m, sprintf("s(%s):dtype%s", pred, dt), pred, range(dl[[pred]], na.rm = TRUE), dt)
    sens[[length(sens) + 1]] <- data.frame(asv_id = id, dtype = dt, predictor = pred, mean_abs_deriv = mean(abs(d)))
  }
}
sens <- do.call(rbind, sens)
write.csv(sens, "sens_one_at_a_time.csv", row.names = FALSE)
res <- summarise_sensitivity(sens)
print(res[order(res$comparison, res$predictor), ], digits = 3, row.names = FALSE)
