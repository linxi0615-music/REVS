# ==============================================================================
# Experiment 5: Strictly Leakage-Free Real-Data Evaluation (Phase 3.4)
# Addresses: R1-C4, R4-C6, R4-C7
#
# Protocol (Scheme A - 20 Repeated Stratified 60% Train / 20% Val / 20% Test):
#   1. All preprocessing (categorical encoding, median imputation, scaling) is
#      fitted STRICTLY on Train (60%) and applied unchanged to Val (20%) & Test (20%).
#   2. Variable selection (REVS, TVS, and all baselines) runs ONCE strictly on Train (60%)
#      to produce a complete feature ranking.
#   3. Optimal feature count k* in {1..min(30, p)} is chosen STRICTLY on Val (20%)
#      using rpart Decision Tree (maxdepth=20, internal xerror cp pruning on Train).
#   4. Final evaluation retrains rpart on Train+Val (80%) using ONLY the fixed
#      validation-selected top-k* features and evaluates Test (20%) STRICTLY ONCE.
#   5. Identical 20 splits are shared across ALL methods AND across q in {10, 20, 30}
#      so Table 5.2 (q=20) and Appendix Table B.8 (q in {10, 20, 30}) are 100% consistent.
#   6. Outputs true SD (not variance!) + paired Wilcoxon & paired t-test p-values
#      + validation-set trajectories for Figure 5.1.
# ==============================================================================

source("R/revs_core.R")
suppressPackageStartupMessages({
  library(rpart)
})

n_runs  <- 20L
n_cores <- 10L
out_dir <- "results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
bart_worker <- "scripts/bart_real_worker.R"

# ------------------------------------------------------------------------------
# 1. Clean Raw Dataset Loaders (no global imputation/scaling — done inside Train!)
# ------------------------------------------------------------------------------
load_communities_raw <- function() {
  fp <- "data/communities+and+crime/communities.csv"
  df <- read.csv(fp, header = FALSE, na.strings = c("", "NA", "?"), stringsAsFactors = FALSE)
  # Drop first 3 UCI non-predictive ID columns: V1=state, V2=communityname, V3=fold
  Y <- as.numeric(df[[ncol(df)]])
  X_df <- df[, 4:(ncol(df) - 1L), drop = FALSE]
  for (j in seq_len(ncol(X_df))) X_df[[j]] <- as.numeric(X_df[[j]])
  colnames(X_df) <- paste0("F", seq_len(ncol(X_df)))
  list(name = "Communities_Crime", task = "reg", X_df = X_df, Y = Y)
}

load_student_reg_raw <- function() {
  fp <- "data/student+performance/student/student-mp.csv"
  df <- read.csv(fp, na.strings = c("", "NA", "?"), stringsAsFactors = FALSE)
  Y <- as.numeric(df$G3)
  X_df <- df[, setdiff(names(df), "G3"), drop = FALSE]
  list(name = "Student_Reg", task = "reg", X_df = X_df, Y = Y)
}

load_student_5cls_raw <- function() {
  f1 <- "data/student+performance/student/student-mat.csv"
  f2 <- "data/student+performance/student/student-por.csv"
  d1 <- read.csv(f1, na.strings = c("", "NA", "?"), stringsAsFactors = FALSE)
  d2 <- read.csv(f2, na.strings = c("", "NA", "?"), stringsAsFactors = FALSE)
  merge_cols <- c("school", "sex", "age", "address", "famsize", "Pstatus",
                  "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet")
  df <- merge(d1, d2, by = merge_cols)
  # Official UCI Cortez & Silva (2008) Erasmus 5-level grading scale on Math G3 (G3.x);
  # exclude both Math final grade (G3.x) and contemporaneous Portuguese final grade (G3.y)
  g <- as.numeric(df$G3.x)
  Y <- factor(ifelse(g <= 9, "F",
              ifelse(g <= 11, "D",
              ifelse(g <= 13, "C",
              ifelse(g <= 15, "B", "A")))),
              levels = c("F", "D", "C", "B", "A"))
  X_df <- df[, setdiff(names(df), c("G3.x", "G3.y")), drop = FALSE]
  list(name = "Student_5Class", task = "cls", X_df = X_df, Y = Y)
}

load_wiki4he_raw <- function() {
  fp <- "data/wiki4he/wiki4HE.csv"
  df <- read.csv(fp, na.strings = c("", "NA", "?"), stringsAsFactors = FALSE)
  df$BI1 <- as.numeric(df$BI1)
  keep <- !is.na(df$BI1)
  df <- df[keep, , drop = FALSE]
  # Behavioral Intention (BI1 >= 4 = High acceptance vs Low/Moderate); drop BI1 & BI2
  Y <- factor(ifelse(df$BI1 >= 4, "High", "Low"), levels = c("Low", "High"))
  X_df <- df[, setdiff(names(df), c("BI1", "BI2")), drop = FALSE]
  for (j in seq_len(ncol(X_df))) X_df[[j]] <- as.numeric(X_df[[j]])
  list(name = "Wiki4He", task = "cls", X_df = X_df, Y = Y)
}

# ------------------------------------------------------------------------------
# 2. Stratified 60 / 20 / 20 Split & Train-Only Preprocessor
# ------------------------------------------------------------------------------
make_stratified_split <- function(Y, task, seed) {
  set.seed(seed)
  n <- length(Y)
  if (task == "cls") {
    strata <- as.factor(Y)
  } else {
    qs <- unique(quantile(Y, probs = seq(0, 1, length.out = 6), na.rm = TRUE))
    strata <- cut(Y, breaks = qs, include.lowest = TRUE)
  }
  tr_idx <- integer(0); va_idx <- integer(0); te_idx <- integer(0)
  for (lv in levels(strata)) {
    idx <- sample(which(strata == lv))
    m <- length(idx)
    n_te <- max(1L, round(0.20 * m))
    n_va <- max(1L, round(0.20 * m))
    if (n_te + n_va >= m) { n_te <- max(1L, floor(m / 4)); n_va <- max(1L, floor(m / 4)) }
    te_idx <- c(te_idx, idx[seq_len(n_te)])
    va_idx <- c(va_idx, idx[(n_te + 1L):(n_te + n_va)])
    tr_idx <- c(tr_idx, idx[(n_te + n_va + 1L):m])
  }
  list(train = sort(tr_idx), val = sort(va_idx), test = sort(te_idx))
}

fit_apply_preprocess <- function(X_df, tr_idx, va_idx, te_idx) {
  p <- ncol(X_df)
  n_tr <- length(tr_idx); n_va <- length(va_idx); n_te <- length(te_idx)
  X_tr <- matrix(0, n_tr, p); X_va <- matrix(0, n_va, p); X_te <- matrix(0, n_te, p)
  colnames(X_tr) <- colnames(X_va) <- colnames(X_te) <- colnames(X_df)

  for (j in seq_len(p)) {
    col <- X_df[[j]]
    tr_v <- col[tr_idx]; va_v <- col[va_idx]; te_v <- col[te_idx]
    if (is.character(col) || is.factor(col)) {
      tr_chr <- as.character(tr_v)
      non_na <- tr_chr[!is.na(tr_chr)]
      mode_lv <- if (length(non_na) > 0) names(sort(table(non_na), decreasing = TRUE))[1] else "UNK"
      lvs <- sort(unique(non_na))
      tr_chr[is.na(tr_chr)] <- mode_lv
      va_chr <- as.character(va_v); va_chr[is.na(va_chr) | !(va_chr %in% lvs)] <- mode_lv
      te_chr <- as.character(te_v); te_chr[is.na(te_chr) | !(te_chr %in% lvs)] <- mode_lv
      tr_num <- as.numeric(factor(tr_chr, levels = lvs))
      va_num <- as.numeric(factor(va_chr, levels = lvs))
      te_num <- as.numeric(factor(te_chr, levels = lvs))
    } else {
      tr_num <- as.numeric(tr_v); va_num <- as.numeric(va_v); te_num <- as.numeric(te_v)
      med <- stats::median(tr_num, na.rm = TRUE)
      if (!is.finite(med)) med <- 0
      tr_num[is.na(tr_num)] <- med
      va_num[is.na(va_num)] <- med
      te_num[is.na(te_num)] <- med
    }
    mu <- mean(tr_num)
    sdv <- stats::sd(tr_num)
    if (!is.finite(sdv) || sdv < 1e-12) sdv <- 1
    X_tr[, j] <- (tr_num - mu) / sdv
    X_va[, j] <- (va_num - mu) / sdv
    X_te[, j] <- (te_num - mu) / sdv
  }
  list(X_tr = X_tr, X_va = X_va, X_te = X_te)
}

# ------------------------------------------------------------------------------
# 3. Feature Ranking Methods (strictly on X_tr, Y_tr)
# ------------------------------------------------------------------------------
call_bart_isolated <- function(method, X_tr, Y_tr, seed, topq = 20L) {
  tmp_t <- tempfile("br_t_", fileext = ".rds")
  tmp_o <- tempfile("br_o_", fileext = ".rds")
  on.exit(unlink(c(tmp_t, tmp_o)), add = TRUE)
  task <- list(method = method, X_tr = X_tr, Y_tr = Y_tr, seed = seed, topq = topq)
  saveRDS(task, tmp_t)
  for (att in 1:4) {
    if (file.exists(tmp_o)) unlink(tmp_o)
    st <- system2("Rscript", args = c(bart_worker, tmp_t, tmp_o), stdout = FALSE, stderr = FALSE)
    if (st == 0L && file.exists(tmp_o)) return(readRDS(tmp_o))
    task$seed <- seed + att * 10000L
    saveRDS(task, tmp_t)
  }
  stop("BART real worker failed: ", method)
}

rank_from_scores <- function(scores) {
  scores[is.na(scores) | !is.finite(scores)] <- 0
  # Random tiny jitter for unbiased tie-breaking
  order(scores + stats::runif(length(scores), 0, 1e-12), decreasing = TRUE)
}

get_ranking <- function(method, X_tr, Y_tr, task, seed, topq = 20L) {
  set.seed(seed)
  p <- ncol(X_tr)
  if (method == "REVS-RF") {
    nt <- if (task == "cls") 85L else 75L
    fit <- revs_run(Y_tr, X_tr, eval_type = "rf", topq = min(topq, p), M_theta = 6L,
                    max_iter = 150L, ntree = nt, rule = "centered_tau", tau = 0.20,
                    explore_mode = "immediate")
    # Scheme B: rank by posterior inclusion probability (preserving Beta(1,1) shrinkage),
    # breaking near-ties within two decimal places (e.g., saturated signals) by mean_imp
    return(order(round(fit$prob, 2), fit$mean_imp, fit$prob, stats::runif(p), decreasing = TRUE))
  }
  if (method == "TVS-RF") {
    nt <- if (task == "cls") 85L else 75L
    fit <- run_tvs_rf(Y_tr, X_tr, max_iter = 150L, ntree = nt,
                      rule = "centered_tau", tau = 0.20)
    return(rank_from_scores(fit$prob))
  }
  if (method %in% c("REVS-BART", "TVS-BART", "BART", "DART")) {
    sc <- call_bart_isolated(method, X_tr, Y_tr, seed, topq = min(topq, p))
    return(rank_from_scores(sc))
  }
  if (method == "RF") {
    nt <- if (task == "cls") 85L else 75L
    rf <- randomForest::randomForest(x = X_tr, y = Y_tr, ntree = nt, importance = TRUE)
    imp <- randomForest::importance(rf, type = 1, scale = TRUE)
    if (is.matrix(imp)) imp <- as.numeric(imp[, 1])
    return(rank_from_scores(imp))
  }
  if (method == "LASSO") {
    cv <- glmnet::cv.glmnet(X_tr, Y_tr, alpha = 1, family = "gaussian")
    b_min <- abs(as.numeric(coef(cv, s = "lambda.min"))[-1])
    # Break zeros by path entry order (sum of |beta| across path)
    path_mag <- rowMeans(abs(as.matrix(cv$glmnet.fit$beta)))
    return(rank_from_scores(b_min * 1e4 + path_mag))
  }
  if (method == "L1-LR") {
    fam <- if (length(levels(Y_tr)) > 2L) "multinomial" else "binomial"
    cv <- glmnet::cv.glmnet(X_tr, Y_tr, alpha = 1, family = fam, nfolds = 5L)
    co <- coef(cv, s = "lambda.min")
    if (is.list(co)) {
      b_min <- Reduce(`+`, lapply(co, function(m) abs(as.numeric(m)[-1])))
      path_mag <- Reduce(`+`, lapply(cv$glmnet.fit$beta, function(m) rowMeans(abs(as.matrix(m)))))
    } else {
      b_min <- abs(as.numeric(co)[-1])
      path_mag <- rowMeans(abs(as.matrix(cv$glmnet.fit$beta)))
    }
    return(rank_from_scores(b_min * 1e4 + path_mag))
  }
  if (method == "SSLASSO") {
    fit <- SSLASSO::SSLASSO(X_tr, Y_tr, lambda1 = 0.1, variance = "unknown")
    bmat <- as.matrix(fit$beta)
    b_last <- abs(bmat[, ncol(bmat)])
    path_mag <- rowMeans(abs(bmat))
    return(rank_from_scores(b_last * 1e4 + path_mag))
  }
  if (method == "SIS") {
    sc <- abs(as.numeric(stats::cor(X_tr, Y_tr)))
    return(rank_from_scores(sc))
  }
  stop("Unknown method: ", method)
}

# ------------------------------------------------------------------------------
# 4. Downstream Decision Tree Evaluator (rpart, maxdepth = 20, Train-only cp pruning)
# ------------------------------------------------------------------------------
eval_dt <- function(X_fit, Y_fit, X_eval, Y_eval, feat_idx, task) {
  df_fit  <- data.frame(Y = Y_fit,  X_fit[, feat_idx, drop = FALSE])
  df_eval <- data.frame(X_eval[, feat_idx, drop = FALSE])
  k <- length(feat_idx)
  n_eval <- length(Y_eval)

  ctrl <- rpart::rpart.control(cp = 0.001, maxdepth = 20L, minsplit = 10L, minbucket = 4L, xval = 5L)
  m_type <- if (task == "cls") "class" else "anova"
  fit <- rpart::rpart(Y ~ ., data = df_fit, method = m_type, control = ctrl)
  # Prune strictly using internal Train xerror (never touches Val or Test)
  cpt <- fit$cptable
  if (!is.null(cpt) && nrow(cpt) > 1L) {
    best_cp <- cpt[which.min(cpt[, "xerror"]), "CP"]
    fit <- rpart::prune(fit, cp = best_cp)
  }

  if (task == "cls") {
    pred <- predict(fit, newdata = df_eval, type = "class")
    return(mean(pred == Y_eval))
  } else {
    pred <- as.numeric(predict(fit, newdata = df_eval))
    ss_res <- sum((Y_eval - pred)^2)
    ss_tot <- sum((Y_eval - mean(Y_eval))^2)
    r2 <- if (ss_tot > 0) 1 - ss_res / ss_tot else 0
    if (n_eval > k + 1L) {
      adj_r2 <- 1 - (1 - r2) * (n_eval - 1) / (n_eval - k - 1)
    } else {
      adj_r2 <- r2
    }
    return(adj_r2)
  }
}

# ------------------------------------------------------------------------------
# 5. Full Dataset Runner (20 splits in parallel)
# ------------------------------------------------------------------------------
run_real_dataset <- function(ds) {
  cat("\n===========================================================================\n")
  cat(sprintf("DATASET: %s (%s) | n=%d, p=%d | %d repeated 60/20/20 splits\n",
              ds$name, ds$task, nrow(ds$X_df), ncol(ds$X_df), n_runs))
  cat("===========================================================================\n")
  flush.console()

  p <- ncol(ds$X_df)
  K_max <- min(30L, p)

  if (ds$task == "reg") {
    # Main methods (default q=20 for REVS) + extra q=10, 30 for Table B.8
    method_specs <- list(
      list(label = "REVS-RF (q=20)",   method = "REVS-RF",   q = 20L),
      list(label = "REVS-RF (q=10)",   method = "REVS-RF",   q = 10L),
      list(label = "REVS-RF (q=30)",   method = "REVS-RF",   q = 30L),
      list(label = "REVS-BART (q=20)", method = "REVS-BART", q = 20L),
      list(label = "REVS-BART (q=10)", method = "REVS-BART", q = 10L),
      list(label = "REVS-BART (q=30)", method = "REVS-BART", q = 30L),
      list(label = "TVS-RF",           method = "TVS-RF",    q = 20L),
      list(label = "TVS-BART",         method = "TVS-BART",  q = 20L),
      list(label = "RF",               method = "RF",        q = 20L),
      list(label = "BART",             method = "BART",      q = 20L),
      list(label = "DART",             method = "DART",      q = 20L),
      list(label = "LASSO",            method = "LASSO",     q = 20L),
      list(label = "SSLASSO",          method = "SSLASSO",   q = 20L),
      list(label = "SIS",              method = "SIS",       q = 20L)
    )
  } else {
    method_specs <- list(
      list(label = "REVS-RF (q=20)",   method = "REVS-RF",   q = 20L),
      list(label = "REVS-RF (q=10)",   method = "REVS-RF",   q = 10L),
      list(label = "REVS-RF (q=30)",   method = "REVS-RF",   q = 30L),
      list(label = "TVS-RF",           method = "TVS-RF",    q = 20L),
      list(label = "RF",               method = "RF",        q = 20L),
      list(label = "L1-LR",            method = "L1-LR",     q = 20L)
    )
  }

  run_one_split <- function(r) {
    sp <- make_stratified_split(ds$Y, ds$task, seed = 3000L + r)
    pp <- fit_apply_preprocess(ds$X_df, sp$train, sp$val, sp$test)
    Y_tr <- ds$Y[sp$train]; Y_va <- ds$Y[sp$val]; Y_te <- ds$Y[sp$test]
    X_trva <- rbind(pp$X_tr, pp$X_va)
    Y_trva <- if (ds$task == "cls") factor(c(as.character(Y_tr), as.character(Y_va)), levels = levels(ds$Y)) else c(Y_tr, Y_va)

    # Full-feature baseline (fitted on Train+Val 80%, evaluated once on Test 20%)
    set.seed(4000L + r)
    base_val  <- eval_dt(pp$X_tr, Y_tr, pp$X_va, Y_va, seq_len(p), ds$task)
    set.seed(5000L + r)
    base_test <- eval_dt(X_trva, Y_trva, pp$X_te, Y_te, seq_len(p), ds$task)

    test_rows <- list(data.frame(
      Dataset = ds$name, Run = r, Method = "All_Features",
      Val_Best = base_val, Test_Score = base_test, Selected_k = p,
      stringsAsFactors = FALSE
    ))
    curve_rows <- list()

    for (spec in method_specs) {
      rk <- get_ranking(spec$method, pp$X_tr, Y_tr, ds$task,
                        seed = 6000L + r * 31L + spec$q, topq = spec$q)
      val_scores <- numeric(K_max)
      for (k in seq_len(K_max)) {
        set.seed(7000L + r * 100L + k)
        val_scores[k] <- eval_dt(pp$X_tr, Y_tr, pp$X_va, Y_va, rk[seq_len(k)], ds$task)
      }
      # Select k* STRICTLY on Val (parsimony tie-break: smallest k achieving max)
      k_star <- which.max(val_scores)
      # Single independent evaluation on Test (retrained on Train+Val using fixed k*)
      set.seed(8000L + r)
      te_score <- eval_dt(X_trva, Y_trva, pp$X_te, Y_te, rk[seq_len(k_star)], ds$task)

      test_rows[[length(test_rows) + 1L]] <- data.frame(
        Dataset = ds$name, Run = r, Method = spec$label,
        Val_Best = val_scores[k_star], Test_Score = te_score, Selected_k = k_star,
        stringsAsFactors = FALSE
      )
      curve_rows[[length(curve_rows) + 1L]] <- data.frame(
        Dataset = ds$name, Run = r, Method = spec$label,
        k = seq_len(K_max), Val_Score = val_scores,
        stringsAsFactors = FALSE
      )
    }
    list(test = do.call(rbind, test_rows), curves = do.call(rbind, curve_rows))
  }

  split_res <- mclapply(seq_len(n_runs), run_one_split, mc.cores = n_cores)
  test_df   <- do.call(rbind, lapply(split_res, `[[`, "test"))
  curves_df <- do.call(rbind, lapply(split_res, `[[`, "curves"))

  # Summarize & run paired significance tests (vs REVS-RF (q=20) and REVS-BART (q=20))
  methods_all <- unique(test_df$Method)
  sum_rows <- list()
  cat(sprintf("%-18s | %-15s | %-15s | %-11s | %-10s | %-10s\n",
              "Method", "Test (Mean+/-SD)", "Val* (Mean+/-SD)", "k* (Mean)", "p_vs_RRF", "p_vs_RBART"))

  rrf_sub <- test_df[test_df$Method == "REVS-RF (q=20)", ]
  rrf_vec <- rrf_sub$Test_Score[order(rrf_sub$Run)]
  rbart_vec <- if (ds$task == "reg") {
    rb_sub <- test_df[test_df$Method == "REVS-BART (q=20)", ]
    rb_sub$Test_Score[order(rb_sub$Run)]
  } else NULL

  for (m in methods_all) {
    sub <- test_df[test_df$Method == m, ]
    sub <- sub[order(sub$Run), ]
    tv <- sub$Test_Score; vv <- sub$Val_Best; kv <- sub$Selected_k

    p_rrf <- if (m == "REVS-RF (q=20)") NA_real_ else
      suppressWarnings(stats::wilcox.test(rrf_vec, tv, paired = TRUE)$p.value)
    p_rrf_t <- if (m == "REVS-RF (q=20)") NA_real_ else
      tryCatch(stats::t.test(rrf_vec, tv, paired = TRUE)$p.value, error = function(e) NA_real_)

    p_rb <- if (is.null(rbart_vec) || m == "REVS-BART (q=20)") NA_real_ else
      suppressWarnings(stats::wilcox.test(rbart_vec, tv, paired = TRUE)$p.value)
    p_rb_t <- if (is.null(rbart_vec) || m == "REVS-BART (q=20)") NA_real_ else
      tryCatch(stats::t.test(rbart_vec, tv, paired = TRUE)$p.value, error = function(e) NA_real_)

    cat(sprintf("%-18s | %s | %s | %5.1f +/- %3.1f | %-10s | %-10s\n",
                m, fmt_ms(mean(tv), sd(tv), 3), fmt_ms(mean(vv), sd(vv), 3),
                mean(kv), sd(kv),
                ifelse(is.na(p_rrf), "-", sprintf("%.4f", p_rrf)),
                ifelse(is.na(p_rb),  "-", sprintf("%.4f", p_rb))))

    sum_rows[[length(sum_rows) + 1L]] <- data.frame(
      Dataset = ds$name, Task = ds$task, Method = m,
      Test_mean = mean(tv), Test_sd = sd(tv),
      Val_mean = mean(vv), Val_sd = sd(vv),
      k_mean = mean(kv), k_sd = sd(kv),
      p_wilcox_vs_REVS_RF = p_rrf, p_ttest_vs_REVS_RF = p_rrf_t,
      p_wilcox_vs_REVS_BART = p_rb, p_ttest_vs_REVS_BART = p_rb_t,
      stringsAsFactors = FALSE
    )
  }
  flush.console()
  list(summary = do.call(rbind, sum_rows), raw_test = test_df, curves = curves_df)
}

datasets <- list(
  load_wiki4he_raw(),
  load_student_5cls_raw(),
  load_student_reg_raw(),
  load_communities_raw()
)

all_sum <- list(); all_raw <- list(); all_curves <- list()
for (i in seq_along(datasets)) {
  res <- run_real_dataset(datasets[[i]])
  all_sum[[i]]    <- res$summary
  all_raw[[i]]    <- res$raw_test
  all_curves[[i]] <- res$curves
  write.csv(do.call(rbind, all_sum), file.path(out_dir, "exp5_real_summary.csv"), row.names = FALSE)
  write.csv(do.call(rbind, all_raw), file.path(out_dir, "exp5_real_raw_test.csv"), row.names = FALSE)
  write.csv(do.call(rbind, all_curves), file.path(out_dir, "exp5_real_val_curves.csv"), row.names = FALSE)
}

real_summary <- do.call(rbind, all_sum)
real_raw     <- do.call(rbind, all_raw)
real_curves  <- do.call(rbind, all_curves)
save(real_summary, real_raw, real_curves, file = file.path(out_dir, "exp5_real_data.RData"))
cat("\nExp 5 (ALL 4 Real Datasets, 20 repeated 60/20/20 splits) finished cleanly!\n")
