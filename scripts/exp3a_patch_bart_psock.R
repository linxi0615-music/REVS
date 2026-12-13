# Clean PSOCK re-run for REVS-BART and TVS-BART on Table 4.1 (exact 50/50 runs, zero fork issues)
source("R/revs_core.R")

out_dir <- "results"
df <- read.csv(file.path(out_dir, "exp3a_main_regression.csv"), stringsAsFactors = FALSE)

cl <- makeCluster(10, type = "PSOCK")
clusterEvalQ(cl, source("R/revs_core.R"))

run_psock_bart <- function(setting_name, gen_expr, mname, n_runs = 50L) {
  clusterExport(cl, varlist = c("gen_expr", "mname"), envir = environment())
  res_list <- parLapply(cl, seq_len(n_runs), function(r) {
    set.seed(2023 + r)
    d <- eval(gen_expr)
    out <- if (mname == "REVS-BART") {
      revs_run(d$Y, d$X, eval_type = "bart", topq = 10, M_theta = 6,
               max_iter = 150, ntree = 10, bart_niter = 200, rule = "centered_tau", tau = 0.20)
    } else {
      run_tvs_bart(d$Y, d$X, max_iter = 300, niter = 200, ntree = 10)
    }
    compute_metrics(out$selected, d$signal, out$time)
  })
  mat <- do.call(rbind, res_list)
  stopifnot(nrow(mat) == n_runs)
  mu <- colMeans(mat); sdv <- apply(mat, 2, sd)
  cat(sprintf("%-26s | %-10s | n=%d | Prec=%5.3f+/-%5.3f Rec=%5.3f+/-%5.3f F1=%5.3f+/-%5.3f Ham=%4.2f+/-%4.2f |S|=%4.2f Time=%5.2fs\n",
              setting_name, mname, nrow(mat),
              mu["Precision"], sdv["Precision"], mu["Recall"], sdv["Recall"],
              mu["F1"], sdv["F1"], mu["Hamming"], sdv["Hamming"], mu["Size"], mu["Time"]))
  list(mu = mu, sdv = sdv, mat = mat)
}

jobs <- list(
  list(st = "Table4.1_Case1_n300_p1000", expr = quote(gen_case1(300, 1000, TRUE)), m = "REVS-BART"),
  list(st = "Table4.1_Case1_n300_p1000", expr = quote(gen_case1(300, 1000, TRUE)), m = "TVS-BART"),
  list(st = "Table4.1_Case2_n1000_p300", expr = quote(gen_case2(1000, 300, TRUE)), m = "REVS-BART"),
  list(st = "Table4.1_Case2_n1000_p300", expr = quote(gen_case2(1000, 300, TRUE)), m = "TVS-BART")
)

bart_raw <- list()
for (jb in jobs) {
  res <- run_psock_bart(jb$st, jb$expr, jb$m, 50L)
  bart_raw[[paste(jb$st, jb$m, sep = "_")]] <- res$mat
  idx <- which(df$Setting == jb$st & df$Method == jb$m)
  df[idx, c("Prec_mean","Prec_sd","Rec_mean","Rec_sd","F1_mean","F1_sd",
            "Ham_mean","Ham_sd","Size_mean","Size_sd","Time_mean","Time_sd")] <-
    c(res$mu["Precision"], res$sdv["Precision"], res$mu["Recall"], res$sdv["Recall"],
      res$mu["F1"], res$sdv["F1"], res$mu["Hamming"], res$sdv["Hamming"],
      res$mu["Size"], res$sdv["Size"], res$mu["Time"], res$sdv["Time"])
}

stopCluster(cl)
write.csv(df, file.path(out_dir, "exp3a_main_regression.csv"), row.names = FALSE)
save(bart_raw, df, file = file.path(out_dir, "exp3a_bart_psock_50runs.RData"))
cat("Patched exp3a_main_regression.csv with exact 50/50 PSOCK BART runs!\n")
