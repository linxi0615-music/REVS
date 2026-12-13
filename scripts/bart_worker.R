# ==============================================================================
# Isolated single-run worker for BART methods (prevents CRAN BART C++ heap
# corruption across long-running worker processes).
# Usage: Rscript bart_worker.R <task_rds> <out_rds>
# ==============================================================================
args <- commandArgs(trailingOnly = TRUE)
task_rds <- args[1]
out_rds  <- args[2]

source("R/revs_core.R")
task <- readRDS(task_rds)

set.seed(task$seed)
d <- eval(task$gen_expr)

out <- switch(task$method,
  "REVS-BART" = revs_run(d$Y, d$X, eval_type = "bart", topq = task$topq,
                         M_theta = task$M_theta, max_iter = task$max_iter,
                         ntree = task$ntree, bart_niter = task$bart_niter,
                         rule = "centered_tau", tau = task$tau,
                         explore_mode = "immediate"),
  "TVS-BART"  = run_tvs_bart(d$Y, d$X, max_iter = task$max_iter,
                             niter = task$bart_niter, ntree = task$ntree),
  "BART"      = run_bart_standalone(d$Y, d$X, niter = task$bart_niter,
                                    ntree = task$ntree, sparse = FALSE),
  "DART"      = run_bart_standalone(d$Y, d$X, niter = task$bart_niter,
                                    ntree = task$ntree, sparse = TRUE),
  stop("Unknown BART method: ", task$method)
)

m <- compute_metrics(out$selected, d$signal, out$time,
                     if (!is.null(out$iterations)) out$iterations else NA_real_)
saveRDS(m, out_rds)
