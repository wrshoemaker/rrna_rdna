# Reviewer A-E1: does the shared CLR reference term Omega(t) = ln G_rRNA - ln G_rDNA respond to the environment?
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df <- read_gam_data("data_for_gam_small.csv")
om <- read.csv("omega.csv")$omega
d <- df[, ALL]
d$y <- om
m <- gam(y ~ s(water_temp, k = 5) + s(specific_conductivity, k = 5) + s(salinity, k = 5) + s(total_nitrogen, k = 5)
         + s(total_phosphorus, k = 5) + s(doc, k = 5) + s(secchi_depth, k = 5) + s(ph, k = 5) + s(dissolved_oxygen, k = 5)
         + s(day_of_year, k = 12, bs = "cc") + s(days, k = 10), data = d, method = "REML")
s <- summary(m)
cat(sprintf("Omega GAM: deviance explained %.2f (n = %d)\n", s$dev.expl, nrow(m$model)))
print(round(s$s.table[, c("edf", "F", "p-value")], 3))
