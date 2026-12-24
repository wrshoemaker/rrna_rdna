# Robustness of the corrected GAM sensitivity result.
#  (1) Reviewer A-E1/O3: CLR reference that excludes the dominant ASV_001 (Nostocaceae).
#  (2) Reviewer A-E3: orthogonalized environmental axes (PCA of the 9 standardized predictors).
#  (3) Reviewer A-E2 / C-2: null for the ratio-vs-rDNA contrast from circularly shifting rRNA relative to rDNA
#      (destroys rRNA-rDNA alignment, keeps each series' autocorrelation). Single-response GAMs, one predictor at a time.
# Load the shared GAM functions (gam_core.R, next to this script). Run with the working directory data/revision_gam/.
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
df0 <- read_gam_data("data_for_gam_small.csv")
ids <- asv_ids(df0)

# Sensitivities from joint models with one environmental predictor at a time (plus the long-term trend).
one_at_a_time <- function(df, preds, extra = "s(days, k = 10, by = dtype)") {
  sens <- list()
  for (pred in preds) for (id in ids) {
    dl <- make_long(df, id)
    m <- gam(as.formula(sprintf("y ~ dtype + s(%s, k = 5, by = dtype) + %s", pred, extra)), data = dl, method = "REML")
    for (dt in c("dna", "rna", "rna_dna")) {
      d <- term_derivative(m, sprintf("s(%s):dtype%s", pred, dt), pred, range(dl[[pred]], na.rm = TRUE), dt)
      sens[[length(sens) + 1]] <- data.frame(asv_id = id, dtype = dt, predictor = pred, mean_abs_deriv = mean(abs(d)))
    }
  }
  do.call(rbind, sens)
}

# Print a sensitivity summary sorted by comparison and predictor.
show <- function(res) print(res[order(res$comparison, res$predictor), ], digits = 3, row.names = FALSE)

cat("==== (1) CLR reference excluding ASV_001 ====\n")
df1 <- df0
for (dt in c("dna", "rna")) {
  cols <- paste0(ids, "_", dt)
  ref <- rowMeans(df0[, cols[-1]])
  for (cc in cols) df1[[cc]] <- df0[[cc]] - ref
}
for (id in ids) df1[[paste0(id, "_rna_dna")]] <- df1[[paste0(id, "_rna")]] - df1[[paste0(id, "_dna")]]
s1 <- one_at_a_time(df1, ENV)
write.csv(s1, "sens_ref_excl_asv1.csv", row.names = FALSE)
show(summarise_sensitivity(s1))
cat("\nexcluding ASV_001 itself from the comparison:\n")
show(summarise_sensitivity(s1[s1$asv_id != "ASV_001", ]))

cat("\n==== (2) PCA axes ====\n")
cc <- complete.cases(df0[, ENV])
pc <- prcomp(df0[cc, ENV], scale. = TRUE)
cat("variance explained:", round(summary(pc)$importance[2, 1:5], 3), "\n")
print(round(pc$rotation[, 1:3], 2))
df2 <- df0[cc, ]
df2$PC1 <- pc$x[, 1]
df2$PC2 <- pc$x[, 2]
df2$PC3 <- pc$x[, 3]
ALL <<- c(ALL, "PC1", "PC2", "PC3")
s2 <- list()
for (id in ids) {
  dl <- make_long(df2, id)
  m <- gam(y ~ dtype + s(PC1, k = 5, by = dtype) + s(PC2, k = 5, by = dtype) + s(PC3, k = 5, by = dtype)
           + s(day_of_year, k = 12, bs = "cc", by = dtype) + s(days, k = 10, by = dtype), data = dl, method = "REML")
  for (pred in c("PC1", "PC2", "PC3")) for (dt in c("dna", "rna", "rna_dna")) {
    d <- term_derivative(m, sprintf("s(%s):dtype%s", pred, dt), pred, range(dl[[pred]]), dt)
    s2[[length(s2) + 1]] <- data.frame(asv_id = id, dtype = dt, predictor = pred, mean_abs_deriv = mean(abs(d)))
  }
  if (id == "ASV_001") {
    cat("concurvity (full) for ASV_001 PCA model, worst case per term:\n")
    print(round(concurvity(m, full = TRUE)["worst", ], 2))
  }
}
s2 <- do.call(rbind, s2)
write.csv(s2, "sens_pca.csv", row.names = FALSE)
show(summarise_sensitivity(s2, preds = c("PC1", "PC2", "PC3")))

cat("\n==== (3) circular-shift null for the ratio-vs-rDNA contrast ====\n")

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

# Scaled contrast median(ratio - rDNA) / IQR(rDNA) per predictor, with rRNA shifted circularly by `shift` samples.
stat <- function(df, shift) {
  n <- nrow(df)
  idx <- if (shift == 0) 1:n else c((shift + 1):n, 1:shift)
  out <- sapply(ENV, function(pred) {
    dna <- sapply(ids, function(id) single(df[[paste0(id, "_dna")]], df[, ALL0], pred))
    rat <- sapply(ids, function(id) single(df[[paste0(id, "_rna")]][idx] - df[[paste0(id, "_dna")]], df[, ALL0], pred))
    median(rat - dna) / diff(quantile(dna, c(0.25, 0.75)))
  })
  out
}
ALL0 <- c(ENV, TIME)
obs <- stat(df0, 0)
cat("observed scaled contrast (ratio - rDNA), single-response models:\n")
print(round(obs, 3))
shifts <- round(seq(12, nrow(df0) - 12, length.out = 19))
null <- t(sapply(shifts, function(s) {
  r <- stat(df0, s)
  cat("shift", s, "done\n")
  r
}))
write.csv(data.frame(shift = shifts, null), "shift_null.csv", row.names = FALSE)
cat("\nnull (19 circular shifts of rRNA, 12..111 samples): median and range per predictor; observed; P(null <= observed)\n")
print(data.frame(predictor = ENV, null_median = round(apply(null, 2, median), 3), null_min = round(apply(null, 2, min), 3),
                 null_max = round(apply(null, 2, max), 3), observed = round(obs, 3),
                 p_lower = round((1 + colSums(sweep(null, 2, obs, "<="))) / (1 + nrow(null)), 3)), row.names = FALSE)
