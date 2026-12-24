# Reviewer A-E3: concurvity among the environmental smooths and the seasonal terms.
# Concurvity depends only on the predictors, so one single-response GAM (ASV_001 rDNA) is representative.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
d <- df[, ALL]
d$y <- df[["ASV_001_dna"]]
m <- gam(y ~ s(water_temp, k = 5) + s(specific_conductivity, k = 5) + s(salinity, k = 5) + s(total_nitrogen, k = 5)
         + s(total_phosphorus, k = 5) + s(doc, k = 5) + s(secchi_depth, k = 5) + s(ph, k = 5) + s(dissolved_oxygen, k = 5)
         + s(day_of_year, k = 12, bs = "cc") + s(days, k = 10), data = d, method = "REML")
cat("complete cases used:", nrow(m$model), "of", nrow(d), "\n\nFull concurvity (each term vs all others):\n")
print(round(concurvity(m, full = TRUE), 2))
pw <- concurvity(m, full = FALSE)$estimate
cat("\nStrongest pairwise concurvity ('estimate'):\n")
pw[lower.tri(pw, diag = TRUE)] <- NA
idx <- which(pw > 0.5, arr.ind = TRUE)
o <- data.frame(a = rownames(pw)[idx[, 1]], b = colnames(pw)[idx[, 2]], estimate = round(pw[idx], 2))
print(o[order(-o$estimate), ], row.names = FALSE)
cat("\nPairwise correlations among environmental variables (complete cases):\n")
print(round(cor(m$model[, ENV]), 2))
