# What the environmental sensitivities themselves exceed (independent-review point on the shifted-alignment null).
# The rRNA-vs-rDNA shift null (r3f/r3h) answers Reviewer A-E2: it breaks the rRNA-rDNA alignment and asks whether the
# ratio's apparent sensitivity is an artefact of differencing two noisy series. It does not ask whether the ratio (or
# rRNA, rDNA) responds to the environment more than an arbitrary autocorrelated covariate would.
# Here the nine environmental predictors are shifted circularly IN TIME, jointly (same shift for all predictors and
# all ASVs), against the biological series, which keep their own alignment (rRNA, rDNA and the ratio stay paired).
# Shifts preserve each predictor's autocorrelation and seasonality and the cross-ASV dependence; shifts near one year
# partly re-align the seasons, which makes the null conservative.
# Statistics per predictor: median over ASVs of the sensitivity index mean|f'| for rDNA, rRNA and the ratio
# (single-response GAMs y ~ s(pred, k = 5) + s(days, k = 10), as in r3f/r3h), and the scaled contrasts
# (ratio - rDNA)/IQR(rDNA) and (rRNA - rDNA)/IQR(rDNA).
# Resumable: one line per shift appended to env_shift_null.csv.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df0 <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df0)
n <- nrow(df0)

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

# Sensitivities and contrasts per predictor with the environmental predictors shifted circularly by `shift` samples.
stat <- function(shift) {
  idx <- if (shift == 0) 1:n else c((shift + 1):n, 1:shift)
  d <- df0[, c(ENV, TIME)]
  d[, ENV] <- df0[idx, ENV]  # environment shifted, biology and time axis not
  out <- c()
  for (pred in ENV) {
    s <- sapply(c("dna", "rna", "rna_dna"), function(dt) sapply(ids, function(id) single(df0[[paste0(id, "_", dt)]], d, pred)))
    iqr <- diff(quantile(s[, "dna"], c(0.25, 0.75)))
    out <- c(out, setNames(c(median(s[, "dna"]), median(s[, "rna"]), median(s[, "rna_dna"]),
                             median(s[, "rna_dna"] - s[, "dna"]) / iqr, median(s[, "rna"] - s[, "dna"]) / iqr),
                           paste(pred, c("med_dna", "med_rna", "med_ratio", "contrast_ratio", "contrast_rna"), sep = "__")))
  }
  out
}
outf <- "env_shift_null.csv"
shifts <- c(0, round(seq(5, n - 5, length.out = 39)))
done <- if (file.exists(outf)) read.csv(outf)$shift else integer(0)
for (s in setdiff(shifts, done)) {
  r <- stat(s)
  write.table(data.frame(shift = s, t(r)), outf, sep = ",", row.names = FALSE,
              col.names = !file.exists(outf), append = file.exists(outf))
  cat("shift", s, "done\n")
}
R <- read.csv(outf)
obs <- R[R$shift == 0, ]
N <- R[R$shift != 0, ]
cat(sprintf("\nnull: %d environmental shifts (5..118 samples); P = (1 + #null >= obs) / (1 + n) for sensitivities, (1 + #null <= obs) / (1 + n) for contrasts\n",
            nrow(N)))
res <- do.call(rbind, lapply(ENV, function(p) {
  f <- function(k, lower = FALSE) {
    o <- obs[[paste0(p, "__", k)]]
    x <- N[[paste0(p, "__", k)]]
    c(obs = o, null_med = median(x), p = (1 + sum(if (lower) x <= o else x >= o)) / (1 + length(x))) }
  data.frame(predictor = p, t(f("med_dna")), t(f("med_rna")), t(f("med_ratio")), t(f("contrast_ratio", TRUE)), t(f("contrast_rna")))
}))
names(res) <- c("predictor",
                "dna_obs", "dna_null", "dna_p",
                "rna_obs", "rna_null", "rna_p",
                "ratio_obs", "ratio_null", "ratio_p",
                "ratio_minus_dna_obs", "ratio_minus_dna_null", "ratio_minus_dna_p_lower",
                "rna_minus_dna_obs", "rna_minus_dna_null", "rna_minus_dna_p_upper")
print(res, digits = 3, row.names = FALSE)
write.csv(res, "env_shift_null_summary.csv", row.names = FALSE)
