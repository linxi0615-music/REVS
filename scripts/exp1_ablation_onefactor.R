# ==============================================================================
# Experiment 1: Strict One-Factor Controlled Ablation + Round-Robin Baseline
# Directly addresses Reviewer #4 Comments 2, 3, and 4 (and fixes R1 Table 7 error)
# All runs use RANDOMIZED signal column positions (zero tie-breaking bias).
#
# Variants (all sharing identical centered_tau=0.20, q=10, M=6, max_iter=150):
#   1. immediate        : Upgraded REVS default (S_t U S^{(m*)} U {j*}, immediate RF)
#   2. immediate_single : UCB-TS target j* only (S_t U {j*}, immediate RF)
#   3. forced           : Original R1 forced +1 on j* without RF evaluation
#   4. no_update        : No exploration target update (evaluates S_t only)
#   5. round_robin      : Budget-matched naive round-robin batch (S_t U S_RR)
#   6. gauss_ucb        : Budget-matched deterministic UCB batch (S_t U S_UCB)
# ==============================================================================

source("R/revs_core.R")

n_runs <- 50L
n_cores <- min(12L, parallel::detectCores())

settings <- list(
  list(name = "Class_p300_n100",  gen = function() gen_case3(n = 100, p = 300, permute = TRUE),  ntree = 85),
  list(name = "Class_p1000_n200", gen = function() gen_case3(n = 200, p = 1000, permute = TRUE), ntree = 85),
  list(name = "RegC1_p1000_n200", gen = function() gen_case1(n = 200, p = 1000, permute = TRUE), ntree = 75),
  list(name = "RegC1_p1000_n300", gen = function() gen_case1(n = 300, p = 1000, permute = TRUE), ntree = 75),
  list(name = "RegC2_p300_n500",  gen = function() gen_case2(n = 500, p = 300, permute = TRUE),  ntree = 75),
  list(name = "RegC2_p1000_n300", gen = function() gen_case2(n = 300, p = 1000, permute = TRUE), ntree = 75)
)

modes <- c("immediate", "immediate_single", "forced", "no_update", "round_robin", "gauss_ucb")

all_rows <- list()
raw_results <- list()

cat(sprintf("Starting Exp 1 (Strict One-Factor Ablation, Randomized Signals): %d settings x %d modes x %d runs\n",
            length(settings), length(modes), n_runs))

for (st in settings) {
  cat("\n===========================================================================\n")
  cat("Setting:", st$name, "\n")
  cat("===========================================================================\n")
  cat(sprintf("%-16s | %-15s | %-15s | %-15s | %-15s | %-13s | %-11s | %-10s\n",
              "Variant", "FDP", "Precision", "Recall", "F1", "Hamming", "|S_hat|", "Time(s)"))
  raw_results[[st$name]] <- list()

  for (md in modes) {
    res_list <- mclapply(seq_len(n_runs), function(r) {
      set.seed(2023 + r)
      d <- st$gen()
      fit <- revs_run(d$Y, d$X, eval_type = "rf", topq = 10, M_theta = 6,
                      max_iter = 150, ntree = st$ntree, rule = "centered_tau",
                      tau = 0.20, explore_mode = md)
      compute_metrics(fit$selected, d$signal, fit$time, fit$iterations)
    }, mc.cores = n_cores)

    mat <- do.call(rbind, res_list)
    raw_results[[st$name]][[md]] <- mat
    mu <- colMeans(mat)
    sdv <- apply(mat, 2, sd)

    cat(sprintf("%-16s | %s | %s | %s | %s | %5.2f +/- %4.2f | %4.2f +/- %4.2f | %5.2f +/- %4.2f\n",
                md,
                fmt_ms(mu["FDP"], sdv["FDP"], 3),
                fmt_ms(mu["Precision"], sdv["Precision"], 3),
                fmt_ms(mu["Recall"], sdv["Recall"], 3),
                fmt_ms(mu["F1"], sdv["F1"], 3),
                mu["Hamming"], sdv["Hamming"],
                mu["Size"], sdv["Size"],
                mu["Time"], sdv["Time"]))

    all_rows[[length(all_rows) + 1L]] <- data.frame(
      Setting = st$name,
      Variant = md,
      FDP_mean = mu["FDP"], FDP_sd = sdv["FDP"],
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

summary_df <- do.call(rbind, all_rows)
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
write.csv(summary_df, file.path(out_dir, "exp1_ablation_summary.csv"), row.names = FALSE)
save(raw_results, summary_df, file = file.path(out_dir, "exp1_ablation.RData"))
cat("\nExp 1 finished and saved to:", out_dir, "\n")
