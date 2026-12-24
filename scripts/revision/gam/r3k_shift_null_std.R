# Reviewer-style check: is rRNA:rDNA less sensitive than rDNA only because it varies less?
# Same single-response GAMs and 99 circular shifts of rRNA against rDNA as r3h, but each sensitivity (mean |f'|) is also
# divided by the SD of its response (rows with the predictor observed), i.e. the sensitivity of the standardized response
# (a GAM fitted with REML is equivariant to rescaling y). Per-ASV values are stored so raw and standardized statistics
# come from the same fits.  Output: shift_null_std_long.csv (resumable by shift), summary printed.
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

# SD of the response over the rows where the predictor is observed.
sdp <- function(y, pred) sd(y[!is.na(df0[[pred]]) & !is.na(y)])
outf <- "shift_null_std_long.csv"
if (!file.exists("sens_dna_std.csv")) {
  rows <- do.call(rbind, lapply(ENV, function(pred) do.call(rbind, lapply(ids, function(id) {
    y <- df0[[paste0(id, "_dna")]]
    data.frame(predictor = pred, asv = id, sens = single(y, df0[, ALL0], pred), sd = sdp(y, pred))
  }))))
  write.csv(rows, "sens_dna_std.csv", row.names = FALSE)
}
n <- nrow(df0)
shifts <- c(0, round(seq(5, n - 5, length.out = 99)))
done <- if (file.exists(outf)) unique(read.csv(outf)$shift) else integer(0)
for (s in setdiff(shifts, done)) {
  idx <- if (s == 0) 1:n else c((s + 1):n, 1:s)
  rows <- do.call(rbind, lapply(ENV, function(pred) do.call(rbind, lapply(ids, function(id) {
    y <- df0[[paste0(id, "_rna")]][idx] - df0[[paste0(id, "_dna")]]
    data.frame(shift = s, predictor = pred, asv = id, sens = single(y, df0[, ALL0], pred), sd = sdp(y, pred)) }))))
  write.table(rows, outf, sep = ",", row.names = FALSE, col.names = !file.exists(outf), append = file.exists(outf))
  cat("shift", s, "done", format(Sys.time()), "\n")
}
