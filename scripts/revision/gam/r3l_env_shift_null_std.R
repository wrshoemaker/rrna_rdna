# Null for the SD-scaled sensitivity contrast of rRNA relative to rDNA (SI figure gam_sensitivity_nulls, panel b).
# Same single-response GAMs (y ~ s(pred, k = 5) + s(days, k = 10)) and the same 39 joint circular shifts of the nine
# environmental predictors in time as r3i_env_shift_null.R, but storing per-ASV sensitivities (mean |f'|) of rDNA and
# rRNA and the SD of each response (rows where the shifted predictor and the response are observed), so that the
# contrast median(sens_rRNA / sd_rRNA - sens_rDNA / sd_rDNA) / IQR(sens_rDNA / sd_rDNA) can be computed for each shift.
# Output: env_shift_null_std_long.csv (resumable by shift).  Run with the working directory data/revision_gam/.
# Optional argument: number of cores (default 1).
# Shared GAM functions
source(file.path(
  dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])),
  "gam_core.R"
))
args <- commandArgs(TRUE)
cores <- if (length(args)) as.integer(args[1]) else 1L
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

# Per-ASV sensitivities and response SDs of rDNA and rRNA with the predictors shifted circularly by `shift` samples.
one_shift <- function(shift) {
  idx <- if (shift == 0) 1:n else c((shift + 1):n, 1:shift)
  d <- df0[, c(ENV, TIME)]
  d[, ENV] <- df0[idx, ENV]
  do.call(rbind, lapply(ENV, function(pred) do.call(rbind, lapply(ids, function(id) do.call(rbind, lapply(c("dna", "rna"), function(dt) {
    y <- df0[[paste0(id, "_", dt)]]
    data.frame(shift = shift, predictor = pred, asv = id, dtype = dt,
               sens = single(y, d, pred), sd = sd(y[!is.na(d[[pred]]) & !is.na(y)]))
  }))))))
}
outf <- "env_shift_null_std_long.csv"
shifts <- c(0, round(seq(5, n - 5, length.out = 39)))
done <- if (file.exists(outf)) unique(read.csv(outf)$shift) else integer(0)
todo <- setdiff(shifts, done)
for (chunk in split(todo, ceiling(seq_along(todo) / cores))) {
  res <- parallel::mclapply(chunk, one_shift, mc.cores = cores)
  for (r in res) write.table(r, outf, sep = ",", row.names = FALSE, col.names = !file.exists(outf), append = file.exists(outf))
  cat("shifts", paste(chunk, collapse = " "), "done", format(Sys.time()), "\n")
}
