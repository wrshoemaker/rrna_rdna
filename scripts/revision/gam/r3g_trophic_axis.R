# Reviewer A-E3: the composite trophic-state axis the reviewer suggested (dissolved oxygen, Secchi depth, DOC),
# as the first principal component of the three standardized variables. Same joint three-response GAM structure
# (by = dtype, REML) and sensitivity index as the main analysis.
#   Model T : y ~ dtype + s(trophic, by) + s(day_of_year, cc, by) + s(days, by)
#   Model TT: Model T + s(water_temp, by)   (temperature is the other dominant seasonal driver)
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df)
vars <- c("dissolved_oxygen", "secchi_depth", "doc")
cc <- complete.cases(df[, c(ENV, TIME)])
pc <- prcomp(df[cc, vars], scale. = TRUE)
cat("trophic axis = PC1 of", vars, "\nloadings:\n")
print(round(pc$rotation[, 1], 2))
cat("variance explained by PC1:", round(summary(pc)$importance[2, 1], 3), "\n")
d <- df[cc, ]
d$trophic <- pc$x[, 1]
cat("correlation of trophic axis with: water_temp", round(cor(d$trophic, d$water_temp), 2), "| day_of_year (cos)",
    round(cor(d$trophic, cos(2 * pi * d$day_of_year / 365)), 2),
    "| (sin)", round(cor(d$trophic, sin(2 * pi * d$day_of_year / 365)), 2), "\n")
ALL <<- c(ALL, "trophic")

# Fit the joint model `form` to every ASV and summarise the sensitivities of `preds` (label is printed).
run <- function(form, preds, label) {
  sens <- list()
  for (id in ids) {
    dl <- make_long(d, id)
    m <- gam(form, data = dl, method = "REML")
    if (id == "ASV_001") {
      cat("\n", label, ": worst-case concurvity for ASV_001\n")
      print(round(concurvity(m, full = TRUE)["worst", ], 2))
    }
    for (pred in preds) for (dt in c("dna", "rna", "rna_dna")) {
      dd <- term_derivative(m, sprintf("s(%s):dtype%s", pred, dt), pred, range(dl[[pred]]), dt)
      sens[[length(sens) + 1]] <- data.frame(asv_id = id, dtype = dt, predictor = pred, mean_abs_deriv = mean(abs(dd)))
    }
  }
  sens <- do.call(rbind, sens)
  res <- summarise_sensitivity(sens, preds = preds)
  cat("\n", label, "\n")
  print(res[order(res$comparison, res$predictor), ], digits = 3, row.names = FALSE)
  sens
}
sT <- run(y ~ dtype + s(trophic, k = 5, by = dtype) + s(day_of_year, k = 12, bs = "cc", by = dtype) + s(days, k = 10, by = dtype),
          "trophic", "Model T (trophic + season + trend)")
sTT <- run(y ~ dtype + s(trophic, k = 5, by = dtype) + s(water_temp, k = 5, by = dtype)
           + s(day_of_year, k = 12, bs = "cc", by = dtype) + s(days, k = 10, by = dtype),
           c("trophic", "water_temp"), "Model TT (trophic + temperature + season + trend)")
write.csv(rbind(cbind(model = "T", sT), cbind(model = "TT", sTT)), "sens_trophic.csv", row.names = FALSE)
