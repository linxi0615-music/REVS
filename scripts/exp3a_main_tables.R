# ==============================================================================
# Experiment 3a: Main Simulation Tables (Table 4.1 Regression & Table 4.2 Class.)
# 50 independent runs per setting, RANDOMIZED signal column positions.
# Directly addresses:
#   - Upgraded Algorithm 3.1 (centered_tau=0.20, S_t U S^{(m*)} U {j*}, confidence stop)
#   - Reviewer #4 C7: standalone RF in regression, SIS-BIC vs SIS-oracle (d=5),
#     LASSO-1se vs LASSO-min, L1-LR-1se vs L1-LR-min
#   - Reports average selected variable count |S_hat| for ALL methods
# ==============================================================================

source("R/revs_core.R")

n_cores <- min(12L, parallel::detectCores())
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

run_reg_suite <- function(label, gen_fn, n_runs = 50L) {
  cat("\n===========================================================================\n")
  cat(sprintf("REGRESSION SUITE: %s (%d runs)\n", label, n_runs))
  cat("===========================================================================\n")
  cat(sprintf("%-14s | %-15s | %-15s | %-15s | %-13s | %-11s | %-11s\n",
              "Method", "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))

  methods <- c("REVS-RF", "TVS-RF", "REVS-BART", "TVS-BART", "RF", "BART", "DART",
               "LASSO-min", "LASSO-1se", "SSLASSO", "SIS-BIC", "SIS-oracle")
  rows <- list()
  raw <- list()

  for (mname in methods) {
    res_list <- mclapply(seq_len(n_runs), function(r) {
      set.seed(2023 + r)
      d <- gen_fn()
      out <- switch(mname,
        "REVS-RF"    = revs_run(d$Y, d$X, eval_type = "rf", topq = 10, M_theta = 6,
                                max_iter = 150, ntree = 75, rule = "centered_tau", tau = 0.20),
        "TVS-RF"     = run_tvs_rf(d$Y, d$X, max_iter = 300, ntree = 75, rule = "centered_tau", tau = 0.20),
        "REVS-BART"  = revs_run(d$Y, d$X, eval_type = "bart", topq = 10, M_theta = 6,
                                max_iter = 150, ntree = 10, bart_niter = 200, rule = "centered_tau", tau = 0.20),
        "TVS-BART"   = run_tvs_bart(d$Y, d$X, max_iter = 300, niter = 200, ntree = 10),
        "RF"         = run_rf_standalone(d$Y, d$X, ntree = 75, rule = "centered_tau", tau = 0.20),
        "BART"       = run_bart_standalone(d$Y, d$X, niter = 300, ntree = 20, sparse = FALSE),
        "DART"       = run_bart_standalone(d$Y, d$X, niter = 300, ntree = 20, sparse = TRUE),
        "LASSO-min"  = run_lasso(d$Y, d$X, s_rule = "lambda.min"),
        "LASSO-1se"  = run_lasso(d$Y, d$X, s_rule = "lambda.1se"),
        "SSLASSO"    = run_sslasso(d$Y, d$X),
        "SIS-BIC"    = run_sis_bic(d$Y, d$X),
        "SIS-oracle" = run_sis_oracle(d$Y, d$X, k = 5)
      )
      compute_metrics(out$selected, d$signal, out$time)
    }, mc.cores = n_cores)

    mat <- do.call(rbind, res_list)
    raw[[mname]] <- mat
    mu <- colMeans(mat)
    sdv <- apply(mat, 2, sd)

    cat(sprintf("%-14s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %6.2f +/- %4.2f\n",
                mname,
                fmt_ms(mu["Precision"], sdv["Precision"], 3),
                fmt_ms(mu["Recall"], sdv["Recall"], 3),
                fmt_ms(mu["F1"], sdv["F1"], 3),
                mu["Hamming"], sdv["Hamming"],
                mu["Size"], sdv["Size"],
                mu["Time"], sdv["Time"]))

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
  list(df = do.call(rbind, rows), raw = raw)
}

run_cls_suite <- function(label, gen_fn, n_runs = 50L) {
  cat("\n===========================================================================\n")
  cat(sprintf("CLASSIFICATION SUITE: %s (%d runs)\n", label, n_runs))
  cat("===========================================================================\n")
  cat(sprintf("%-14s | %-15s | %-15s | %-15s | %-13s | %-11s | %-11s\n",
              "Method", "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))

  methods <- c("REVS-RF", "TVS-RF", "RF", "L1-LR-min", "L1-LR-1se")
  rows <- list()
  raw <- list()

  for (mname in methods) {
    res_list <- mclapply(seq_len(n_runs), function(r) {
      set.seed(2023 + r)
      d <- gen_fn()
      out <- switch(mname,
        "REVS-RF"   = revs_run(d$Y, d$X, eval_type = "rf", topq = 10, M_theta = 6,
                               max_iter = 150, ntree = 85, rule = "centered_tau", tau = 0.20),
        "TVS-RF"    = run_tvs_rf(d$Y, d$X, max_iter = 300, ntree = 85, rule = "centered_tau", tau = 0.20),
        "RF"        = run_rf_standalone(d$Y, d$X, ntree = 85, rule = "centered_tau", tau = 0.20),
        "L1-LR-min" = run_l1_lr(d$Y, d$X, s_rule = "lambda.min"),
        "L1-LR-1se" = run_l1_lr(d$Y, d$X, s_rule = "lambda.1se")
      )
      compute_metrics(out$selected, d$signal, out$time)
    }, mc.cores = n_cores)

    mat <- do.call(rbind, res_list)
    raw[[mname]] <- mat
    mu <- colMeans(mat)
    sdv <- apply(mat, 2, sd)

    cat(sprintf("%-14s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %6.2f +/- %4.2f\n",
                mname,
                fmt_ms(mu["Precision"], sdv["Precision"], 3),
                fmt_ms(mu["Recall"], sdv["Recall"], 3),
                fmt_ms(mu["F1"], sdv["F1"], 3),
                mu["Hamming"], sdv["Hamming"],
                mu["Size"], sdv["Size"],
                mu["Time"], sdv["Time"]))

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
  list(df = do.call(rbind, rows), raw = raw)
}

# Main Table 4.1 (Case 1 n=300,p=1000 & Case 2 n=1000,p=300)
r_t41_c1 <- run_reg_suite("Table4.1_Case1_n300_p1000", function() gen_case1(300, 1000, TRUE), n_runs = 50L)
write.csv(r_t41_c1$df, file.path(out_dir, "exp3a_t41_c1.csv"), row.names = FALSE)

r_t41_c2 <- run_reg_suite("Table4.1_Case2_n1000_p300", function() gen_case2(1000, 300, TRUE), n_runs = 50L)
main_reg_df <- rbind(r_t41_c1$df, r_t41_c2$df)
write.csv(main_reg_df, file.path(out_dir, "exp3a_main_regression.csv"), row.names = FALSE)

# Main Table 4.2 (Class n=2000,p=500 & n=500,p=2000)
c_t42_a  <- run_cls_suite("Table4.2_Class_n2000_p500", function() gen_case3(2000, 500, permute = TRUE), n_runs = 50L)
write.csv(c_t42_a$df, file.path(out_dir, "exp3a_t42_a.csv"), row.names = FALSE)

c_t42_b  <- run_cls_suite("Table4.2_Class_n500_p2000", function() gen_case3(500, 2000, permute = TRUE), n_runs = 50L)
main_cls_df <- rbind(c_t42_a$df, c_t42_b$df)
write.csv(main_cls_df, file.path(out_dir, "exp3a_main_classification.csv"), row.names = FALSE)

save(r_t41_c1, r_t41_c2, c_t42_a, c_t42_b, main_reg_df, main_cls_df,
     file = file.path(out_dir, "exp3a_main.RData"))
cat("\nExp 3a (Main Tables 4.1 & 4.2) finished and saved to:", out_dir, "\n")
