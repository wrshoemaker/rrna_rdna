# Revision analysis 4i (Reviewer A-E6): phylogenetic regression (PGLS) of time-averaged phi on ln(16S operon copy number).
# Unit: ASV (n = 7, genus-level rrnDB means; data/revision_copy_number_points.tsv), as in the OLS of r4a_copy_number.py.
# Phylogeny: RAxML best tree of the 21 ASVs plus the Prochlorococcus outgroup, rooted on the outgroup, pruned to the 7 ASVs.
# GLS with the full Brownian covariance (vcv of the tree; non-ultrametric, so tips keep their own variances) and Pagel's
# lambda (off-diagonals x lambda), sigma^2 by ML; slope SE and P use the REML-style residual variance (df = n - 2).
# Reports: lambda for phi and for ln(copy number) alone, the lambda profile of the regression, ML lambda with LR tests
# against lambda = 0 and 1, and the slope across lambda. A homoscedastic variant (correlation matrix, as in
# nlme::corPagel/corBrownian) is printed for comparison.
# Usage: Rscript r4i_pgls_copy_number.R tree points.tsv
suppressMessages(library(ape))
a <- commandArgs(TRUE)
tr <- read.tree(a[1])
d <- read.delim(a[2], stringsAsFactors = FALSE)
tr <- root(tr, grep("Prochlorococcus", tr$tip.label, value = TRUE), resolve.root = TRUE)
stopifnot(all(d$sequence %in% tr$tip.label))
tp <- keep.tip(tr, d$sequence)
tp$tip.label <- paste0("ASV", d$asv[match(tp$tip.label, d$sequence)])
d$id <- paste0("ASV", d$asv)
cat("pruned tree:", write.tree(tp), "\n")
V0 <- vcv(tp)[d$id, d$id]
n <- nrow(d)
y <- d$phi_mean
X <- cbind(1, log(d$copy_number))

# GLS fit with Pagel's lambda fixed at lam: returns lambda, slope, SE, P and log-likelihood (or lambda and log-likelihood
# for an intercept-only X). corr = TRUE uses the correlation matrix (homoscedastic variant).
gls_lam <- function(lam, y, X, corr = FALSE) {
  V <- if (corr) cov2cor(V0) else V0
  V <- lam * V + (1 - lam) * diag(diag(V))
  Vi <- solve(V)
  A <- t(X) %*% Vi %*% X
  b <- solve(A, t(X) %*% Vi %*% y)
  r <- y - X %*% b
  q <- as.numeric(t(r) %*% Vi %*% r)
  ll <- -0.5 * (n * log(2 * pi * q / n) + as.numeric(determinant(V)$modulus) + n)
  if (ncol(X) == 1) return(c(lam = lam, ll = ll))
  se <- sqrt(diag(q / (n - ncol(X)) * solve(A)))
  c(lam = lam, slope = b[2], se = se[2], P = 2 * pt(-abs(b[2] / se[2]), n - ncol(X)), ll = ll)
}

# Maximum-likelihood lambda on [0, 1] and the log-likelihood at it.
mlfit <- function(y, X, corr = FALSE) {
  o <- optimize(function(l) -gls_lam(l, y, X, corr)["ll"], c(0, 1))
  c(lam = unname(o$minimum), ll = unname(-o$objective))
}
cat("\nphylogenetic signal of each trait alone (intercept-only, full covariance):\n")
for (v in list(list("phi", y), list("ln copy number", X[, 2]))) {
  m <- mlfit(v[[2]], matrix(1, n, 1))
  lr <- 2 * (m["ll"] - gls_lam(0, v[[2]], matrix(1, n, 1))["ll"])
  cat(sprintf("  %-15s ML lambda %.2f; LR vs lambda = 0: %.2f, P = %.3f (boundary, halved)\n",
              v[[1]], m["lam"], lr, pchisq(lr, 1, lower.tail = FALSE) / 2))
}
for (corr in c(FALSE, TRUE)) {
  cat(if (corr) "\nhomoscedastic variant (correlation matrix):\n" else "\nregression, full Brownian covariance (standard PGLS):\n")
  print(round(t(sapply(c(0, 0.25, 0.5, 0.75, 0.9, 1), function(l) gls_lam(l, y, X, corr))), 4))
  m <- mlfit(y, X, corr)
  f <- gls_lam(m["lam"], y, X, corr)
  grid <- seq(0, 1, 0.01)
  prof <- sapply(grid, function(l) gls_lam(l, y, X, corr)["ll"])
  lr0 <- 2 * (m["ll"] - gls_lam(0, y, X, corr)["ll"])
  lr1 <- 2 * (m["ll"] - gls_lam(1, y, X, corr)["ll"])
  cat(sprintf("ML lambda %.2f (95%% profile CI %.2f-%.2f); slope %.2f (SE %.2f), P = %.4f\nLR vs lambda = 0: %.2f; vs lambda = 1 (Brownian): %.2f, P = %.3f\n",
              m["lam"], min(grid[prof > m["ll"] - 1.92]), max(grid[prof > m["ll"] - 1.92]),
              f["slope"], f["se"], f["P"], lr0, lr1, pchisq(lr1, 1, lower.tail = FALSE)))
}
