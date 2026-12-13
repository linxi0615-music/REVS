# ==============================================================================
# Experiment 3b: Appendix Tables B.2 - B.5 (30 runs, randomized signals)
# Uses mclapply for RF/linear baselines and isolated subprocess workers
# (bart_worker.R) with auto-retry for BART/DART/REVS-BART/TVS-BART.
# ==============================================================================

source("R/revs_core.R")

n_cores <- 10L
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
worker_script <- "scripts/bart_worker.R"

run_bart_method_isolated <- function(mname, gen_expr, n_runs = 30L, n_cores = 10L) {
  tmp_dir <- tempfile("bart_apdx_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  max_it <- if (mname == "TVS-BART") 300L else 150L
  nt     <- if (mname %in% c("REVS-BART", "TVS-BART")) 10L else 20L
  bniter <- if (mname %in% c("REVS-BART", "TVS-BART")) 200L else 300L

  res_list <- mclapply(seq_len(n_runs), function(r) {
    task_rds <- file.path(tmp_dir, sprintf("task_%03d.rds", r))
    out_rds  <- file.path(tmp_dir, sprintf("out_%03d.rds", r))
    task <- list(
      seed = 2023L + r,
      gen_expr = gen_expr,
      method = mname,
      topq = 10L,
      M_theta = 6L,
      max_iter = max_it,
      ntree = nt,
      bart_niter = bniter,
      tau = 0.20
    )
    saveRDS(task, task_rds)
    for (attempt in 1:4) {
      if (file.exists(out_rds)) unlink(out_rds)
      status <- system2("Rscript", args = c(worker_script, task_rds, out_rds),
                        stdout = FALSE, stderr = FALSE)
      if (status == 0L && file.exists(out_rds)) {
        return(readRDS(out_rds))
      }
      task$seed <- 2023L + r + attempt * 10000L
      saveRDS(task, task_rds)
    }
    stop("BART worker failed after 4 attempts for ", mname, " r=", r)
  }, mc.cores = n_cores)
  do.call(rbind, res_list)
}

run_reg_apdx <- function(label, gen_expr, n_runs = 30L) {
  cat("\n===========================================================================\n")
  cat(sprintf("APPENDIX REGRESSION: %s (%d runs)\n", label, n_runs))
  cat("===========================================================================\n")
  cat(sprintf("%-14s | %-15s | %-15s | %-15s | %-13s | %-11s | %-10s\n",
              "Method", "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))
  flush.console()

  methods <- c("REVS-RF", "TVS-RF", "REVS-BART", "TVS-BART", "RF", "BART", "DART",
               "LASSO-min", "LASSO-1se", "SSLASSO", "SIS-BIC", "SIS-oracle")
  bart_methods <- c("REVS-BART", "TVS-BART", "BART", "DART")
  rows <- list()

  for (mname in methods) {
    if (mname %in% bart_methods) {
      mat <- run_bart_method_isolated(mname, gen_expr, n_runs = n_runs, n_cores = n_cores)
    } else {
      res_list <- mclapply(seq_len(n_runs), function(r) {
        set.seed(2023L + r)
        d <- eval(gen_expr)
        out <- switch(mname,
          "REVS-RF"    = revs_run(d$Y, d$X, eval_type = "rf", topq = 10L, M_theta = 6L,
                                  max_iter = 150L, ntree = 75L, rule = "centered_tau", tau = 0.20),
          "TVS-RF"     = run_tvs_rf(d$Y, d$X, max_iter = 300L, ntree = 75L, rule = "centered_tau", tau = 0.20),
          "RF"         = run_rf_standalone(d$Y, d$X, ntree = 75L, rule = "centered_tau", tau = 0.20),
          "LASSO-min"  = run_lasso(d$Y, d$X, s_rule = "lambda.min"),
          "LASSO-1se"  = run_lasso(d$Y, d$X, s_rule = "lambda.1se"),
          "SSLASSO"    = run_sslasso(d$Y, d$X),
          "SIS-BIC"    = run_sis_bic(d$Y, d$X),
          "SIS-oracle" = run_sis_oracle(d$Y, d$X, k = 5L)
        )
        compute_metrics(out$selected, d$signal, out$time)
      }, mc.cores = n_cores)
      mat <- do.call(rbind, res_list)
    }

    stopifnot(nrow(mat) == n_runs)
    mu <- colMeans(mat); sdv <- apply(mat, 2, sd)
    cat(sprintf("%-14s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %5.2f +/- %4.2f\n",
                mname, fmt_ms(mu["Precision"], sdv["Precision"], 3),
                fmt_ms(mu["Recall"], sdv["Recall"], 3), fmt_ms(mu["F1"], sdv["F1"], 3),
                mu["Hamming"], sdv["Hamming"], mu["Size"], sdv["Size"], mu["Time"], sdv["Time"]))
    flush.console()
    rows[[length(rows) + 1L]] <- data.frame(
      Setting = label, Method = mname,
      Prec_mean = mu["Precision"], Prec_sd = sdv["Precision"],
      Rec_mean = mu["Recall"], Rec_sd = sdv["Recall"],
      F1_mean = mu["F1"], F1_sd = sdv["F1"],
      Ham_mean = mu["Hamming"], Ham_sd = sdv["Hamming"],
      Size_mean = mu["Size"], Size_sd = sdv["Size"],
      Time_mean = mu["Time"], Time_sd = sdv["Time"],
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

run_cls_apdx <- function(label, gen_expr, n_runs = 30L) {
  cat("\n===========================================================================\n")
  cat(sprintf("APPENDIX CLASSIFICATION: %s (%d runs)\n", label, n_runs))
  cat("===========================================================================\n")
  cat(sprintf("%-14s | %-15s | %-15s | %-15s | %-13s | %-11s | %-10s\n",
              "Method", "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))
  flush.console()

  methods <- c("REVS-RF", "TVS-RF", "RF", "L1-LR-min", "L1-LR-1se")
  rows <- list()

  for (mname in methods) {
    res_list <- mclapply(seq_len(n_runs), function(r) {
      set.seed(2023L + r)
      d <- eval(gen_expr)
      out <- switch(mname,
        "REVS-RF"   = revs_run(d$Y, d$X, eval_type = "rf", topq = 10L, M_theta = 6L,
                               max_iter = 150L, ntree = 85L, rule = "centered_tau", tau = 0.20),
        "TVS-RF"    = run_tvs_rf(d$Y, d$X, max_iter = 300L, ntree = 85L, rule = "centered_tau", tau = 0.20),
        "RF"        = run_rf_standalone(d$Y, d$X, ntree = 85L, rule = "centered_tau", tau = 0.20),
        "L1-LR-min" = run_l1_lr(d$Y, d$X, s_rule = "lambda.min"),
        "L1-LR-1se" = run_l1_lr(d$Y, d$X, s_rule = "lambda.1se")
      )
      compute_metrics(out$selected, d$signal, out$time)
    }, mc.cores = n_cores)
    mat <- do.call(rbind, res_list)
    stopifnot(nrow(mat) == n_runs)
    mu <- colMeans(mat); sdv <- apply(mat, 2, sd)
    cat(sprintf("%-14s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %5.2f +/- %4.2f\n",
                mname, fmt_ms(mu["Precision"], sdv["Precision"], 3),
                fmt_ms(mu["Recall"], sdv["Recall"], 3), fmt_ms(mu["F1"], sdv["F1"], 3),
                mu["Hamming"], sdv["Hamming"], mu["Size"], sdv["Size"], mu["Time"], sdv["Time"]))
    flush.console()
    rows[[length(rows) + 1L]] <- data.frame(
      Setting = label, Method = mname,
      Prec_mean = mu["Precision"], Prec_sd = sdv["Precision"],
      Rec_mean = mu["Recall"], Rec_sd = sdv["Recall"],
      F1_mean = mu["F1"], F1_sd = sdv["F1"],
      Ham_mean = mu["Hamming"], Ham_sd = sdv["Hamming"],
      Size_mean = mu["Size"], Size_sd = sdv["Size"],
      Time_mean = mu["Time"], Time_sd = sdv["Time"],
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

reg_parts <- list()
reg_parts[[1]] <- run_reg_apdx("TableB2_Case1_n200_p1000", quote(gen_case1(200, 1000, TRUE)), 30L)
write.csv(do.call(rbind, reg_parts), file.path(out_dir, "exp3b_appendix_regression.csv"), row.names = FALSE)
reg_parts[[2]] <- run_reg_apdx("TableB2_Case1_n500_p1000", quote(gen_case1(500, 1000, TRUE)), 30L)
write.csv(do.call(rbind, reg_parts), file.path(out_dir, "exp3b_appendix_regression.csv"), row.names = FALSE)
reg_parts[[3]] <- run_reg_apdx("TableB4_Case2_n1000_p500", quote(gen_case2(1000, 500, TRUE)), 30L)
write.csv(do.call(rbind, reg_parts), file.path(out_dir, "exp3b_appendix_regression.csv"), row.names = FALSE)
reg_parts[[4]] <- run_reg_apdx("TableB4_Case2_n1000_p200", quote(gen_case2(1000, 200, TRUE)), 30L)
apdx_reg_df <- do.call(rbind, reg_parts)
write.csv(apdx_reg_df, file.path(out_dir, "exp3b_appendix_regression.csv"), row.names = FALSE)

cls_parts <- list()
cls_parts[[1]] <- run_cls_apdx("TableB3_Class_n200_p2000", quote(gen_case3(200, 2000, permute = TRUE)), 30L)
write.csv(do.call(rbind, cls_parts), file.path(out_dir, "exp3b_appendix_classification.csv"), row.names = FALSE)
cls_parts[[2]] <- run_cls_apdx("TableB3_Class_n100_p2000", quote(gen_case3(100, 2000, permute = TRUE)), 30L)
write.csv(do.call(rbind, cls_parts), file.path(out_dir, "exp3b_appendix_classification.csv"), row.names = FALSE)
cls_parts[[3]] <- run_cls_apdx("TableB5_Class_n2000_p200", quote(gen_case3(2000, 200, permute = TRUE)), 30L)
write.csv(do.call(rbind, cls_parts), file.path(out_dir, "exp3b_appendix_classification.csv"), row.names = FALSE)
cls_parts[[4]] <- run_cls_apdx("TableB5_Class_n2000_p100", quote(gen_case3(2000, 100, permute = TRUE)), 30L)
apdx_cls_df <- do.call(rbind, cls_parts)
write.csv(apdx_cls_df, file.path(out_dir, "exp3b_appendix_classification.csv"), row.names = FALSE)

save(apdx_reg_df, apdx_cls_df, file = file.path(out_dir, "exp3b_appendix.RData"))
cat("\nExp 3b finished (100% exact 30/30) and saved!\n")
