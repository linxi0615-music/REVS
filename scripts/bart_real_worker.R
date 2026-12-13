# ==============================================================================
# Isolated single-run BART ranking worker for Real-Data Experiments (Phase 3.4)
# Prevents CRAN BART C++ heap corruption across long-running R workers.
# ==============================================================================
args <- commandArgs(trailingOnly = TRUE)
task_rds <- args[1]
out_rds  <- args[2]

source("R/revs_core.R")
task <- readRDS(task_rds)

set.seed(task$seed)
X <- task$X_tr
Y <- task$Y_tr

scores <- switch(task$method,
  "REVS-BART" = {
    fit <- revs_run(Y, X, eval_type = "bart", topq = task$topq, M_theta = 6L,
                    max_iter = 150L, ntree = 10L, bart_niter = 200L,
                    rule = "centered_tau", tau = 0.20, explore_mode = "immediate")
    # Scheme B: rank by posterior probability (preserving Beta(1,1) shrinkage),
    # breaking near-ties within two decimal places by mean normalized importance
    round(fit$prob, 2) + 1e-4 * fit$mean_imp + 1e-7 * fit$prob
  },
  "TVS-BART" = {
    fit <- run_tvs_bart(Y, X, max_iter = 150L, niter = 200L, ntree = 10L)
    fit$prob
  },
  "BART" = {
    invisible(capture.output(
      fit <- BART::wbart(x.train = X, y.train = Y, ndpost = 300L, ntree = 20L,
                         sparse = FALSE, printevery = 100000L)
    ))
    v <- if (!is.null(fit$varcount.mean)) as.numeric(fit$varcount.mean) else colMeans(fit$varcount)
    v[is.na(v)] <- 0
    v
  },
  "DART" = {
    invisible(capture.output(
      fit <- BART::wbart(x.train = X, y.train = Y, ndpost = 300L, ntree = 20L,
                         sparse = TRUE, printevery = 100000L)
    ))
    v <- if (!is.null(fit$varcount.mean)) as.numeric(fit$varcount.mean) else colMeans(fit$varcount)
    v[is.na(v)] <- 0
    v
  },
  stop("Unknown BART method: ", task$method)
)

scores[is.na(scores) | !is.finite(scores)] <- 0
saveRDS(scores, out_rds)
