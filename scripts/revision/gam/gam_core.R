# Core of the GAM sensitivity analysis (Reviewer A-E1/E2/E3, C-2), mgcv only.
# Model specification copied from scripts/compare_gam_analysis.R. The sensitivity index
# (mean |f'| over a 100-point grid spanning the observed predictor range) is computed by
# central differences on the smooth's own coefficients, as gratia::derivatives() does.

suppressPackageStartupMessages(library(mgcv))

ENV  <- c("water_temp", "specific_conductivity", "salinity", "total_nitrogen", "total_phosphorus",
          "doc", "secchi_depth", "ph", "dissolved_oxygen")
TIME <- c("day_of_year", "days")
ALL  <- c(ENV, TIME)

# Read the wide GAM table (one row per variable, one column per sample) into a samples x variables data frame.
read_gam_data <- function(path) {
  raw <- read.csv(path, header = FALSE, stringsAsFactors = FALSE)
  rn <- raw[[1]]
  m <- t(as.matrix(raw[, -1]))
  colnames(m) <- rn
  df <- as.data.frame(apply(m, 2, as.numeric))
  df[, colnames(df) != "sample_number"]
}

# ASV identifiers present in the table (column names without the _dna / _rna / _rna_dna suffix).
asv_ids <- function(df) unique(sub("_(dna|rna|rna_dna)$", "", grep("^ASV_", names(df), value = TRUE)))

# Stack rDNA, rRNA and rRNA:rDNA of one ASV into one long table with a factor dtype (the joint three-response model).
make_long <- function(df, id) {
  out <- lapply(c("dna", "rna", "rna_dna"), function(dt) {
    d <- df[, ALL]
    d$y <- df[[paste0(id, "_", dt)]]
    d$dtype <- dt
    d
  })
  out <- do.call(rbind, out)
  out$dtype <- factor(out$dtype, levels = c("dna", "rna", "rna_dna"))
  out
}

# Joint GAM of the three responses: a smooth of every environmental predictor, the seasonal cycle and the long-term trend, each by dtype.
fit_joint <- function(dl) {
  gam(y ~ dtype
      + s(water_temp, k = 5, by = dtype) + s(specific_conductivity, k = 5, by = dtype)
      + s(salinity, k = 5, by = dtype) + s(total_nitrogen, k = 5, by = dtype)
      + s(total_phosphorus, k = 5, by = dtype) + s(doc, k = 5, by = dtype)
      + s(secchi_depth, k = 5, by = dtype) + s(ph, k = 5, by = dtype)
      + s(dissolved_oxygen, k = 5, by = dtype)
      + s(day_of_year, k = 12, bs = "cc", by = dtype) + s(days, k = 10, bs = "tp", by = dtype),
      data = dl, method = "REML")
}

# derivative of one smooth term on a grid (central differences on the lpmatrix columns of that term)
term_derivative <- function(m, label, pred, xrange, dt = NULL, n = 100, eps = 1e-7) {
  sm <- which(sapply(m$smooth, function(s) s$label) == label)
  if (length(sm) != 1) return(NULL)
  cols <- m$smooth[[sm]]$first.para:m$smooth[[sm]]$last.para
  grid <- seq(xrange[1], xrange[2], length.out = n)
  base <- as.data.frame(lapply(m$model[, intersect(ALL, names(m$model)), drop = FALSE], median, na.rm = TRUE))
  nd <- base[rep(1, n), , drop = FALSE]
  if (!is.null(dt)) nd$dtype <- factor(dt, levels = levels(m$model$dtype))
  up <- nd
  dn <- nd
  up[[pred]] <- grid + eps
  dn[[pred]] <- grid - eps
  Xu <- predict(m, up, type = "lpmatrix")[, cols, drop = FALSE]
  Xd <- predict(m, dn, type = "lpmatrix")[, cols, drop = FALSE]
  as.vector((Xu - Xd) %*% coef(m)[cols]) / (2 * eps)
}

# Sensitivity index (mean |f'|) of every predictor and response for one ASV.
sensitivity_joint <- function(m, dl, id) {
  out <- list()
  for (pred in ALL) {
    xr <- range(dl[[pred]], na.rm = TRUE)
    for (dt in c("dna", "rna", "rna_dna")) {
      d <- term_derivative(m, paste0("s(", pred, "):dtype", dt), pred, xr, dt)
      if (is.null(d)) next
      out[[length(out) + 1]] <- data.frame(asv_id = id, dtype = dt, predictor = pred, mean_abs_deriv = mean(abs(d)))
    }
  }
  do.call(rbind, out)
}

# Scaled median difference and paired Wilcoxon, as in plot_time_vs_env_and_gam_sensitivity.py
summarise_sensitivity <- function(sens, preds = ENV) {
  res <- list()
  for (pred in preds) for (alt in c("rna", "rna_dna")) {
    s <- sens[sens$predictor == pred, ]
    d <- s[s$dtype == "dna", ]
    a <- s[s$dtype == alt, ]
    d <- d[order(d$asv_id), ]
    a <- a[match(d$asv_id, a$asv_id), ]
    diff <- a$mean_abs_deriv - d$mean_abs_deriv
    iqr <- diff(quantile(d$mean_abs_deriv, c(0.25, 0.75)))
    p <- suppressWarnings(wilcox.test(a$mean_abs_deriv, d$mean_abs_deriv, paired = TRUE)$p.value)
    res[[length(res) + 1]] <- data.frame(predictor = pred, comparison = paste0(alt, "_vs_dna"),
                                         median_diff = median(diff), scaled_diff = median(diff) / iqr, p_raw = p)
  }
  res <- do.call(rbind, res)
  res$p_bh <- p.adjust(res$p_raw, "BH")
  res
}
