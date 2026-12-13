# ==============================================================================
# Experiment 2: Binarization Rule Comparison (FOR RESPONSE LETTER to Reviewer #1 C1)
# Compares:
#   1. median_ge    : Original subset-median rule (Imp >= median)
#   2. abs_3        : Raw absolute z-score threshold (Imp > 3.0)
#   3. centered_tau : Upgraded baseline-adjusted normalized threshold (tau = 0.20)
# Across q in {5, 7, 10, 15} on Case 1, Case 2, and Case 3 (50 runs, randomized signals)
# ==============================================================================

source("R/revs_core.R")

n_runs <- 50L
n_cores <- min(12L, parallel::detectCores())

settings <- list(
  list(name = "Case1_n300_p1000",  gen = function() gen_case1(n = 300, p = 1000, permute = TRUE), ntree = 75),
  list(name = "Case2_n1000_p300",  gen = function() gen_case2(n = 1000, p = 300, permute = TRUE), ntree = 75),
  list(name = "Case3_n500_p2000",  gen = function() gen_case3(n = 500, p = 2000, permute = TRUE), ntree = 85)
)

rules <- c("median_ge", "abs_3", "centered_tau")
qs <- c(5L, 7L, 10L, 15L)

all_rows <- list()
raw_results <- list()

cat(sprintf("Starting Exp 2 (Threshold Comparison for Response Letter): %d settings x %d q x %d rules x %d runs\n",
            length(settings), length(qs), length(rules), n_runs))

for (st in settings) {
  cat("\n===========================================================================\n")
  cat("Setting:", st$name, "\n")
  cat("===========================================================================\n")
  raw_results[[st$name]] <- list()

  for (q in qs) {
    cat(sprintf("\n--- q = %d ---\n", q))
    cat(sprintf("%-14s | %-15s | %-15s | %-15s | %-13s | %-11s\n",
                "Rule", "Precision", "Recall", "F1", "Hamming", "|S_hat|"))
    q_key <- paste0("q", q)
    raw_results[[st$name]][[q_key]] <- list()

    for (rl in rules) {
      res_list <- mclapply(seq_len(n_runs), function(r) {
        set.seed(2023 + r)
        d <- st$gen()
        fit <- revs_run(d$Y, d$X, eval_type = "rf", topq = q, M_theta = 6,
                        max_iter = 150, ntree = st$ntree, rule = rl,
                        tau = 0.20, explore_mode = "immediate")
        compute_metrics(fit$selected, d$signal, fit$time, fit$iterations)
      }, mc.cores = n_cores)

      mat <- do.call(rbind, res_list)
      raw_results[[st$name]][[q_key]][[rl]] <- mat
      mu <- colMeans(mat)
      sdv <- apply(mat, 2, sd)

      cat(sprintf("%-14s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f\n",
                  rl,
                  fmt_ms(mu["Precision"], sdv["Precision"], 3),
                  fmt_ms(mu["Recall"], sdv["Recall"], 3),
                  fmt_ms(mu["F1"], sdv["F1"], 3),
                  mu["Hamming"], sdv["Hamming"],
                  mu["Size"], sdv["Size"]))

      all_rows[[length(all_rows) + 1L]] <- data.frame(
        Setting = st$name, q = q, Rule = rl,
        Prec_mean = mu["Precision"], Prec_sd = sdv["Precision"],
        Rec_mean = mu["Recall"], Rec_sd = sdv["Recall"],
        F1_mean = mu["F1"], F1_sd = sdv["F1"],
        Ham_mean = mu["Hamming"], Ham_sd = sdv["Hamming"],
        Size_mean = mu["Size"], Size_sd = sdv["Size"],
        Time_mean = mu["Time"], Time_sd = sdv["Time"],
        stringsAsFactors = FALSE
      )
    }
  }
}

summary_df <- do.call(rbind, all_rows)
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
write.csv(summary_df, file.path(out_dir, "exp2_threshold_comparison.csv"), row.names = FALSE)
save(raw_results, summary_df, file = file.path(out_dir, "exp2_threshold_comparison.RData"))
cat("\nExp 2 finished and saved to:", out_dir, "\n")
