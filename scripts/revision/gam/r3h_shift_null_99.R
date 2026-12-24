# Reviewer A-E2 / C-2: finer-resolution version of the circular-shift null in r3f (section 3):
# 99 circular shifts of rRNA against rDNA (5..118 samples) instead of 19, so the smallest attainable P is 0.01.
# Same statistic: scaled median difference of mean |f'| (ratio - rDNA) from single-response GAMs y ~ s(pred) + s(days).
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df0 <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df0)
ALL0 <- c(ENV, TIME)

# Mean |f'| of predictor pred in a single-response GAM y ~ s(pred, k = 5) + s(days, k = 10).
single <- function(y, d, pred) {
  d$y <- y
  m <- gam(as.formula(sprintf("y ~ s(%s, k = 5) + s(days, k = 10)", pred)), data = d, method = "REML")
  sm <- which(sapply(m$smooth, function(s) s$label) == sprintf("s(%s)", pred))
  cols <- m$smooth[[sm]]$first.para:m$smooth[[sm]]$last.para
  g <- seq(min(d[[pred]], na.rm = TRUE), max(d[[pred]], na.rm = TRUE), length.out = 100)
  nd <- as.data.frame(lapply(d[, c(pred, "days"), drop = FALSE], median, na.rm = TRUE))[rep(1, 100), ]
  up <- nd
  dn <- nd
  up[[pred]] <- g + 1e-7
  dn[[pred]] <- g - 1e-7
  # central-difference derivative of the smooth on the grid, then its mean absolute value
  mean(abs(((predict(m, up, type = "lpmatrix")[, cols]
             - predict(m, dn, type = "lpmatrix")[, cols]) %*% coef(m)[cols]) / 2e-7))
}
dna_sens <- lapply(ENV, function(pred) sapply(ids, function(id) single(df0[[paste0(id, "_dna")]], df0[, ALL0], pred)))
names(dna_sens) <- ENV

# Scaled contrast median(ratio - rDNA) / IQR(rDNA) per predictor, with rRNA shifted circularly by `shift` samples.
stat <- function(shift) {
  n <- nrow(df0)
  idx <- if (shift == 0) 1:n else c((shift + 1):n, 1:shift)
  sapply(ENV, function(pred) {
    dna <- dna_sens[[pred]]
    rat <- sapply(ids, function(id) single(df0[[paste0(id, "_rna")]][idx] - df0[[paste0(id, "_dna")]], df0[, ALL0], pred))
    unname(median(rat - dna) / diff(quantile(dna, c(0.25, 0.75))))
  })
}
obs <- stat(0)
shifts <- round(seq(5, nrow(df0) - 5, length.out = 99))
# resumable: one line per shift appended to shift_null_99.csv
outf <- "shift_null_99.csv"
done <- if (file.exists(outf)) read.csv(outf)$shift else integer(0)
for (s in setdiff(shifts, done)) {
  r <- stat(s)
  write.table(data.frame(shift = s, t(r)), outf, sep = ",", row.names = FALSE,
              col.names = !file.exists(outf), append = file.exists(outf))
  cat("shift", s, "done\n")
}
null <- as.matrix(read.csv(outf)[, -1])
colnames(null) <- ENV  # columns are in ENV order
cat("null (99 circular shifts of rRNA, 5..118 samples)\n")
print(data.frame(predictor = ENV, null_median = round(apply(null, 2, median), 3), null_min = round(apply(null, 2, min), 3),
                 null_max = round(apply(null, 2, max), 3), observed = round(obs, 3),
                 p_lower = round((1 + colSums(sweep(null, 2, obs, "<="))) / (1 + nrow(null)), 3)), row.names = FALSE)
