# ==============================================================================
# Experiment 6: Anytime Confidence-Calibrated Stopping Rule Verification (p = 50)
# Verifies empirically that U_t = empty triggers prior to T_max under an
# extended budget (T_max = 3000) and achieves exact support recovery.
# ==============================================================================
source("R/revs_core.R")

n_runs  <- 10L
n_cores <- min(10L, parallel::detectCores())

res_list <- mclapply(seq_len(n_runs), function(r) {
  set.seed(9000L + r)
  d <- gen_case1(n = 300, p = 50, permute = TRUE)
  fit <- revs_run(d$Y, d$X, eval_type = "rf", topq = 10, M_theta = 6,
                  max_iter = 3000, ntree = 75, delta = 1e-3, h = 1e-3,
                  rule = "centered_tau", tau = 0.20, explore_mode = "immediate")
  m <- compute_metrics(fit$selected, d$signal, fit$time, fit$iterations)
  stopped_early <- as.integer(fit$iterations < 3000L)
  c(Run = r, Stopped_Early = stopped_early, m)
}, mc.cores = n_cores)

df <- as.data.frame(do.call(rbind, res_list))
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
write.csv(df, file.path(out_dir, "exp6_stopping_demo.csv"), row.names = FALSE)

cat("=== Stopping Rule Verification (Case 1, n=300, p=50, q=10, delta=1e-3, T_max=3000) ===\n")
print(df)
cat(sprintf("\nTriggered U_T = empty: %d / %d runs\n", sum(df$Stopped_Early), nrow(df)))
cat(sprintf("Stopping T: mean = %.1f +/- %.1f (min = %d, max = %d)\n",
            mean(df$Iters), sd(df$Iters), min(df$Iters), max(df$Iters)))
cat(sprintf("Precision = %.3f +/- %.3f | Recall = %.3f +/- %.3f | F1 = %.3f +/- %.3f | Hamming = %.2f +/- %.2f\n",
            mean(df$Precision), sd(df$Precision), mean(df$Recall), sd(df$Recall),
            mean(df$F1), sd(df$F1), mean(df$Hamming), sd(df$Hamming)))
