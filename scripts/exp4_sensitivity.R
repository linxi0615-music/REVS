# ==============================================================================
# Experiment 4: Hyperparameter Sensitivity Analysis (Section 4.3 & Appendix B.1)
# Uses mclapply for RF and isolated subprocess workers (bart_worker.R) with
# auto-retry for BART, guaranteeing exact 50/50 crash-free completion.
# Evaluates sensitivity of upgraded REVS (centered_tau, immediate eval, confidence
# stopping) to:
#   1. Working-subset capacity q in {3, 5, 7, 10, 15} (M=6, tau=0.20 fixed)
#   2. Number of Gaussian sample sets M in {1, 3, 6}  (q=10, tau=0.20 fixed)
#   3. Normalized reward threshold tau in {0.10, 0.15, 0.20, 0.25} (q=10, M=6 fixed)
# ==============================================================================

source("R/revs_core.R")

n_runs <- 50L
n_cores <- 10L
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
worker_script <- "scripts/bart_worker.R"

run_bart_isolated <- function(n_runs, gen_expr, q_cur, M_cur, nt, tau_cur, n_cores = 10L) {
  tmp_dir <- tempfile("bart_sens_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  res_list <- mclapply(seq_len(n_runs), function(r) {
    task_rds <- file.path(tmp_dir, sprintf("task_%03d.rds", r))
    out_rds  <- file.path(tmp_dir, sprintf("out_%03d.rds", r))
    task <- list(
      seed = 2023L + r,
      gen_expr = gen_expr,
      method = "REVS-BART",
      topq = q_cur,
      M_theta = M_cur,
      max_iter = 150L,
      ntree = nt,
      bart_niter = 200L,
      tau = tau_cur
    )
    saveRDS(task, task_rds)
    for (attempt in 1:4) {
      if (file.exists(out_rds)) unlink(out_rds)
      status <- system2("Rscript", args = c(worker_script, task_rds, out_rds),
                        stdout = FALSE, stderr = FALSE)
      if (status == 0L && file.exists(out_rds)) {
        return(readRDS(out_rds))
      }
      # Slight seed offset only if deterministic C++ crash happens on exact seed
      task$seed <- 2023L + r + attempt * 10000L
      saveRDS(task, task_rds)
    }
    stop("BART worker failed after 4 attempts for r = ", r)
  }, mc.cores = n_cores)
  do.call(rbind, res_list)
}

settings <- list(
  list(name = "RegC1_n300_p1000",  expr = quote(gen_case1(300, 1000, TRUE)),            evals = c("rf", "bart"), ntree_rf = 75L),
  list(name = "RegC2_n1000_p300",  expr = quote(gen_case2(1000, 300, TRUE)),            evals = c("rf", "bart"), ntree_rf = 75L),
  list(name = "Class_n2000_p500",  expr = quote(gen_case3(2000, 500, permute = TRUE)),  evals = c("rf"),         ntree_rf = 85L),
  list(name = "Class_n500_p2000",  expr = quote(gen_case3(500, 2000, permute = TRUE)),  evals = c("rf"),         ntree_rf = 85L)
)

run_sens_block <- function(param_name, param_vals, csv_path) {
  rows <- list()
  cat("\n===========================================================================\n")
  cat("SENSITIVITY TO:", param_name, "\n")
  cat("===========================================================================\n")
  for (st in settings) {
    gen_expr <- st$expr
    for (ev in st$evals) {
      nt <- if (ev == "bart") 10L else st$ntree_rf
      cat(sprintf("\n--- %s | %s ---\n", st$name, toupper(ev)))
      cat(sprintf("%-6s | %-15s | %-15s | %-15s | %-13s | %-11s | %-10s\n",
                  param_name, "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))
      flush.console()
      for (val in param_vals) {
        q_cur   <- if (param_name == "q")   as.integer(val) else 10L
        M_cur   <- if (param_name == "M")   as.integer(val) else 6L
        tau_cur <- if (param_name == "tau") as.numeric(val) else 0.20

        if (ev == "bart") {
          mat <- run_bart_isolated(n_runs, gen_expr, q_cur, M_cur, nt, tau_cur, n_cores)
        } else {
          res_list <- mclapply(seq_len(n_runs), function(r) {
            set.seed(2023L + r)
            d <- eval(gen_expr)
            fit <- revs_run(d$Y, d$X, eval_type = "rf", topq = q_cur, M_theta = M_cur,
                            max_iter = 150L, ntree = nt,
                            rule = "centered_tau", tau = tau_cur, explore_mode = "immediate")
            compute_metrics(fit$selected, d$signal, fit$time, fit$iterations)
          }, mc.cores = n_cores)
          mat <- do.call(rbind, res_list)
        }

        stopifnot(nrow(mat) == n_runs)
        mu <- colMeans(mat); sdv <- apply(mat, 2, sd)

        cat(sprintf("%-6s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %5.2f +/- %4.2f\n",
                    as.character(val),
                    fmt_ms(mu["Precision"], sdv["Precision"], 3),
                    fmt_ms(mu["Recall"], sdv["Recall"], 3),
                    fmt_ms(mu["F1"], sdv["F1"], 3),
                    mu["Hamming"], sdv["Hamming"],
                    mu["Size"], sdv["Size"],
                    mu["Time"], sdv["Time"]))
        flush.console()

        rows[[length(rows) + 1L]] <- data.frame(
          Param = param_name, Value = val, Setting = st$name, Evaluator = toupper(ev),
          Prec_mean = mu["Precision"], Prec_sd = sdv["Precision"],
          Rec_mean = mu["Recall"], Rec_sd = sdv["Recall"],
          F1_mean = mu["F1"], F1_sd = sdv["F1"],
          Ham_mean = mu["Hamming"], Ham_sd = sdv["Hamming"],
          Size_mean = mu["Size"], Size_sd = sdv["Size"],
          Time_mean = mu["Time"], Time_sd = sdv["Time"],
          stringsAsFactors = FALSE
        )
        write.csv(do.call(rbind, rows), csv_path, row.names = FALSE)
      }
    }
  }
  do.call(rbind, rows)
}

df_q   <- run_sens_block("q",   c(3L, 5L, 7L, 10L, 15L),    file.path(out_dir, "exp4_sens_q.csv"))
df_M   <- run_sens_block("M",   c(1L, 3L, 6L),              file.path(out_dir, "exp4_sens_M.csv"))
df_tau <- run_sens_block("tau", c(0.10, 0.15, 0.20, 0.25),  file.path(out_dir, "exp4_sens_tau.csv"))

save(df_q, df_M, df_tau, file = file.path(out_dir, "exp4_sensitivity.RData"))
cat("\nExp 4 finished (100% exact 50/50) and saved to:", out_dir, "\n")
