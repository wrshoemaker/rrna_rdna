# Reviewer A-E2: rRNA and rDNA as a bivariate Gaussian GAM (separate variances, correlated residuals),
# with the ratio's smooth derived as the difference of the two fitted smooths (no third response).
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df)
rhs <- "~ s(water_temp, k = 5) + s(specific_conductivity, k = 5) + s(salinity, k = 5) + s(total_nitrogen, k = 5) + s(total_phosphorus, k = 5) + s(doc, k = 5) + s(secchi_depth, k = 5) + s(ph, k = 5) + s(dissolved_oxygen, k = 5) + s(day_of_year, k = 12, bs = 'cc') + s(days, k = 10)"
sens <- list()
rho <- c()
sds <- NULL
for (id in ids) {
  d <- df[, ALL]
  d$rna <- df[[paste0(id, "_rna")]]
  d$dna <- df[[paste0(id, "_dna")]]
  m <- gam(list(as.formula(paste("rna", rhs)), as.formula(paste("dna", rhs))), family = mvn(d = 2), data = d)
  V <- solve(crossprod(m$family$data$R))
  rho[id] <- V[1, 2] / sqrt(V[1, 1] * V[2, 2])
  sds <- rbind(sds, sqrt(diag(V)))
  for (pred in ALL) {
    xr <- range(m$model[[pred]], na.rm = TRUE)
    dr <- term_derivative(m, sprintf("s(%s)", pred), pred, xr)
    dd <- term_derivative(m, sprintf("s.1(%s)", pred), pred, xr)
    sens[[length(sens) + 1]] <- data.frame(asv_id = id, dtype = c("rna", "dna", "rna_dna"), predictor = pred,
                                           mean_abs_deriv = c(mean(abs(dr)), mean(abs(dd)), mean(abs(dr - dd))))
  }
  cat(id, "done\n")
}
sens <- do.call(rbind, sens)
write.csv(sens, "sens_mvn.csv", row.names = FALSE)
cat(sprintf("\nresidual correlation rRNA-rDNA: median %.2f (range %.2f to %.2f); residual SD rRNA/rDNA ratio median %.2f\n",
            median(rho), min(rho), max(rho), median(sds[, 1] / sds[, 2])))
res <- summarise_sensitivity(sens)
print(res[order(res$comparison, res$predictor), ], digits = 3, row.names = FALSE)
