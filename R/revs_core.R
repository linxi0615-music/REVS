# ==============================================================================
# Core Library for REVS (Neurocomputing R2 Revision - Finalized Algorithm)
#
# Finalized REVS (Route 1):
#   1. Baseline-adjusted (median-centered) normalized importance thresholding:
#        Imp_j(t) = (I_j - median(I)) / (max(I) - median(I)),  r_j(t) = I{Imp_j >= tau}
#      Unified default: tau = 0.20 (both RF and BART; BART uses ntree=10 per TVS)
#   2. Optimistic merged immediate evaluation:
#        S_tilde_t = S_t U S^{(m*)} U {j*}  (|S_tilde_t| <= 2q + 1)
#      - Zero artificial +1 bias (every update is genuine RF/BART feedback)
#      - 100% permutation-invariant (random tie-breaking + randomized signal tests)
#   3. Anytime martingale confidence stopping (Lemma A.1 & Theorem 3.1):
#        rad_j(t) = sqrt(log(4 * p * N_j(t)^2 / delta) / (2 * N_j(t)))
#        U_t = {j : N_j(t) == 0 or |r_bar_j(t) - 0.5| <= rad_j(t)}
#        Stop when U_t == empty; output {j : theta_hat_j > 0.5}
# ==============================================================================

suppressPackageStartupMessages({
  library(randomForest)
  library(BART)
  library(glmnet)
  library(SSLASSO)
  library(SIS)
  library(parallel)
})

# ------------------------------------------------------------------------------
# 1. Synthetic Data Generators (with optional column permutation for unbiased tests)
# ------------------------------------------------------------------------------
permute_dataset <- function(d) {
  p <- ncol(d$X)
  perm <- sample.int(p)
  X_new <- d$X[, perm, drop = FALSE]
  colnames(X_new) <- paste0("X", seq_len(p))
  sig_new <- sort(match(d$signal, perm))
  list(X = X_new, Y = d$Y, signal = sig_new)
}

gen_case1 <- function(n = 200, p = 1000, permute = TRUE) {
  X <- matrix(runif(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("X", seq_len(p))
  Y <- 10 * sin(pi * X[, 1] * X[, 2]) +
    20 * (X[, 3] - 0.5)^2 +
    10 * X[, 4] +
    5 * X[, 5] +
    rnorm(n, 0, 1)
  d <- list(X = X, Y = Y, signal = 1:5)
  if (permute) permute_dataset(d) else d
}

gen_case2 <- function(n = 1000, p = 300, permute = TRUE) {
  e <- rnorm(n)
  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  X <- pnorm((X + e) / 2)
  colnames(X) <- paste0("X", seq_len(p))
  Y <- (10 * X[, 2]) / (1 + X[, 1]^2) +
    5 * sin(X[, 3] * X[, 4]) +
    2 * X[, 5] +
    rnorm(n, 0, sqrt(0.5))
  d <- list(X = X, Y = Y, signal = 1:5)
  if (permute) permute_dataset(d) else d
}

gen_case3 <- function(n = 500, p = 2000, sigma = 0.3, permute = TRUE) {
  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("X", seq_len(p))
  s0 <- 3.2 * X[, 1] + 2.8 * X[, 2] - 1.5 * X[, 3] + 2.1 * X[, 4] - 1.8 * X[, 5] +
    rnorm(n, 0, sigma) + 2 + 0.8 * sin(pi * X[, 1] * X[, 2]) + 0.5 * (X[, 3]^2)
  s1 <- -2.5 * X[, 1] + 1.9 * X[, 2] + 2.3 * X[, 3] - 1.7 * X[, 4] + 2.0 * X[, 5] +
    rnorm(n, 0, sigma) + 0 + 0.6 * cos(pi * X[, 3] * X[, 4]) + 0.4 * (X[, 5]^2)
  s2 <- -1.8 * X[, 1] - 2.2 * X[, 2] + 1.2 * X[, 3] - 2.4 * X[, 4] - 1.5 * X[, 5] +
    rnorm(n, 0, sigma) - 2 + 0.7 * sin(pi * X[, 5] * X[, 1]) + 0.3 * (X[, 2]^2)
  scores <- cbind(s0, s1, s2)
  scores <- scores - apply(scores, 1, max)
  probs <- exp(scores) / rowSums(exp(scores))
  Y <- factor(apply(probs, 1, function(pr) sample(0:2, 1, prob = pr)), levels = 0:2)
  d <- list(X = X, Y = Y, signal = 1:5)
  if (permute) permute_dataset(d) else d
}

# ------------------------------------------------------------------------------
# 2. Reward Binarization & Evaluators (RF & BART)
# ------------------------------------------------------------------------------
binarize_importance <- function(imp, rule = "centered_tau", tau = 0.20) {
  imp[is.na(imp) | !is.finite(imp)] <- 0
  if (rule == "centered_tau") {
    med <- stats::median(imp)
    mx <- max(imp)
    if (mx > med) as.numeric(((imp - med) / (mx - med)) >= tau) else rep(0, length(imp))
  } else if (rule == "norm_tau") {
    mx <- max(imp)
    if (mx > 0) as.numeric((imp / mx) >= tau) else rep(0, length(imp))
  } else if (rule == "median_ge") {
    as.numeric(imp >= stats::median(imp))
  } else if (rule == "median_gt") {
    as.numeric(imp > stats::median(imp))
  } else if (rule == "abs_3") {
    as.numeric(imp > 3.0)
  } else if (rule == "abs_2") {
    as.numeric(imp > 2.0)
  } else if (rule == "abs_5") {
    as.numeric(imp > 5.0)
  } else {
    stop("Unknown binarization rule: ", rule)
  }
}

eval_reward_rf <- function(Y, X, idx, ntree = 75, rule = "centered_tau", tau = 0.20, return_imp = FALSE) {
  if (length(idx) == 0) return(if (return_imp) list(rv = numeric(0), norm_imp = numeric(0)) else numeric(0))
  X_sel <- X[, idx, drop = FALSE]
  tryCatch({
    rf <- randomForest::randomForest(x = X_sel, y = Y, ntree = ntree, importance = TRUE)
    imp <- randomForest::importance(rf, type = 1, scale = TRUE)
    if (is.matrix(imp)) imp <- as.numeric(imp[, 1])
    imp[is.na(imp) | !is.finite(imp)] <- 0
    rv <- binarize_importance(imp, rule = rule, tau = tau)
    if (!return_imp) return(rv)
    med <- stats::median(imp); mx <- max(imp)
    ni <- if (mx > med) (imp - med) / (mx - med) else rep(0, length(imp))
    list(rv = rv, norm_imp = ni)
  }, error = function(e) {
    z <- rep(0, length(idx))
    if (return_imp) list(rv = z, norm_imp = z) else z
  })
}

eval_reward_bart <- function(Y, X, idx, niter = 200, ntree = 10, sparse = FALSE,
                             rule = "centered_tau", tau = 0.20, return_imp = FALSE) {
  if (length(idx) == 0) return(if (return_imp) list(rv = numeric(0), norm_imp = numeric(0)) else numeric(0))
  X_sel <- X[, idx, drop = FALSE]
  tryCatch({
    invisible(capture.output(
      fit <- BART::wbart(x.train = X_sel, y.train = Y, ndpost = niter,
                         ntree = ntree, sparse = sparse, printevery = 100000)
    ))
    imp <- if (!is.null(fit$varcount.mean)) as.numeric(fit$varcount.mean) else colMeans(fit$varcount)
    imp[is.na(imp) | !is.finite(imp)] <- 0
    rv <- binarize_importance(imp, rule = rule, tau = tau)
    if (!return_imp) return(rv)
    med <- stats::median(imp); mx <- max(imp)
    ni <- if (mx > med) (imp - med) / (mx - med) else rep(0, length(imp))
    list(rv = rv, norm_imp = ni)
  }, error = function(e) {
    z <- rep(0, length(idx))
    if (return_imp) list(rv = z, norm_imp = z) else z
  })
}

# ------------------------------------------------------------------------------
# 3. REVS Main Algorithm & Controlled Ablation Variants
#    explore_mode:
#      - "immediate"        : Default REVS: S_tilde_t = S_t U S^{(m*)} U {j*}
#      - "immediate_single" : UCB-TS targeting, evaluate S_t U {j*} only
#      - "forced"           : Original R1 forced +1 on j* without immediate eval
#      - "no_update"        : Evaluate S_t only (no exploration target)
#      - "round_robin"      : Budget-matched naive round-robin batch S_t U S_RR
#      - "gauss_ucb"        : Deterministic UCB top-q batch S_t U S_UCB
# ------------------------------------------------------------------------------
revs_run <- function(Y, X,
                     eval_type = "rf",
                     topq = 10,
                     M_theta = 6,
                     max_iter = 150,
                     ntree = NULL,
                     bart_niter = 200,
                     bart_sparse = FALSE,
                     delta = 1e-3,
                     h = 1e-3,
                     rule = "centered_tau",
                     tau = 0.20,
                     explore_mode = "immediate") {
  t0 <- Sys.time()
  p <- ncol(X)
  if (is.null(ntree)) {
    if (eval_type == "bart") {
      ntree <- 10
    } else {
      ntree <- if (is.factor(Y)) 85 else 75
    }
  }
  topq_eff <- min(topq, p)

  A <- rep(1, p)
  B <- rep(1, p)
  N_obs <- rep(0L, p)
  imp_sum <- numeric(p)
  phi_h <- stats::qnorm(1 - h)
  if (!is.finite(phi_h) || phi_h <= 0) phi_h <- 3

  rr_order <- sample.int(p)
  rr_pos <- 0L
  final_iter <- max_iter

  for (t in seq_len(max_iter)) {
    Ni_post <- A + B
    theta_hat <- A / Ni_post

    # Empirical mean & anytime martingale confidence radius (Lemma A.1)
    n_safe <- pmax(N_obs, 1L)
    r_bar <- ifelse(N_obs > 0L, (A - 1) / n_safe, 0.5)
    rad <- ifelse(N_obs > 0L, sqrt(log(4 * p * (as.numeric(n_safe)^2) / delta) / (2 * n_safe)), Inf)
    uncertain <- which(N_obs == 0L | abs(r_bar - 0.5) <= rad)

    if (length(uncertain) == 0L) {
      final_iter <- t - 1L
      break
    }

    # Random tie-breaking for permutation invariance
    S_hat <- order(theta_hat + stats::runif(p, 0, 1e-12), decreasing = TRUE)[seq_len(topq_eff)]

    log_I <- max(log(2), lchoose(p, topq_eff))
    L1t <- log(12) + 2 * log_I + 2 * log(t) - log(delta)
    C_t <- L1t / (phi_h^2 + 1e-8)

    pull_idx <- NULL
    S_exp <- integer(0)

    if (explore_mode == "no_update") {
      eval_idx <- S_hat
    } else if (explore_mode == "round_robin") {
      # Budget-matched naive round-robin batch of up to topq_eff uncertain arms
      take_n <- min(topq_eff, length(uncertain))
      picked <- integer(take_n)
      cnt <- 0L
      while (cnt < take_n) {
        rr_pos <- (rr_pos %% p) + 1L
        v <- rr_order[rr_pos]
        if (v %in% uncertain) {
          cnt <- cnt + 1L
          picked[cnt] <- v
        }
      }
      eval_idx <- union(S_hat, picked)
    } else if (explore_mode == "gauss_ucb") {
      # Deterministic UCB score theta_hat + sqrt(C_t / Ni_post)
      ucb_score <- theta_hat + sqrt(C_t / Ni_post)
      take_n <- min(topq_eff, length(uncertain))
      ord_u <- uncertain[order(ucb_score[uncertain] + stats::runif(length(uncertain), 0, 1e-12),
                               decreasing = TRUE)[seq_len(take_n)]]
      eval_idx <- union(S_hat, ord_u)
    } else {
      # REVS Reinforced Exploration: M Gaussian sample sets with UCB-augmented variance
      sd_vec <- sqrt(C_t / Ni_post)
      best_gap <- -Inf
      S_tilde_star <- S_hat
      for (m in seq_len(M_theta)) {
        th <- stats::rnorm(p, mean = theta_hat, sd = sd_vec)
        S_tilde <- order(th, decreasing = TRUE)[seq_len(topq_eff)]
        gap <- sum(th[S_tilde]) - sum(th[S_hat])
        if (gap > best_gap) {
          best_gap <- gap
          S_tilde_star <- S_tilde
        }
      }
      exch <- union(setdiff(S_hat, S_tilde_star), setdiff(S_tilde_star, S_hat))
      cand <- intersect(exch, uncertain)
      if (length(cand) == 0L) cand <- uncertain
      pull_idx <- cand[which.min(N_obs[cand])]

      if (explore_mode == "immediate") {
        eval_idx <- union(union(S_hat, S_tilde_star), pull_idx)
      } else if (explore_mode == "immediate_single") {
        eval_idx <- union(S_hat, pull_idx)
      } else if (explore_mode == "forced") {
        eval_idx <- S_hat
      } else {
        stop("Unknown explore_mode: ", explore_mode)
      }
    }

    if (eval_type == "rf") {
      ev_res <- eval_reward_rf(Y, X, eval_idx, ntree = ntree, rule = rule, tau = tau, return_imp = TRUE)
    } else {
      ev_res <- eval_reward_bart(Y, X, eval_idx, niter = bart_niter, ntree = ntree,
                                 sparse = bart_sparse, rule = rule, tau = tau, return_imp = TRUE)
    }
    rv <- ev_res$rv

    A[eval_idx] <- A[eval_idx] + rv
    B[eval_idx] <- B[eval_idx] + (1 - rv)
    N_obs[eval_idx] <- N_obs[eval_idx] + 1L
    imp_sum[eval_idx] <- imp_sum[eval_idx] + ev_res$norm_imp

    if (explore_mode == "forced" && !is.null(pull_idx) && !(pull_idx %in% eval_idx)) {
      # Forced +1 only when pull_idx was not evaluated in eval_idx; keeps A + B - 2 == N_obs exact
      A[pull_idx] <- A[pull_idx] + 1
      N_obs[pull_idx] <- N_obs[pull_idx] + 1L
    }
  }

  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  prob <- A / (A + B)
  mean_imp <- ifelse(N_obs > 0L, imp_sum / pmax(N_obs, 1L), 0)
  list(prob = prob, mean_imp = mean_imp, selected = which(prob > 0.5), A = A, B = B,
       N_obs = N_obs, iterations = final_iter, time = elapsed)
}

# ------------------------------------------------------------------------------
# 4. Baseline Methods
# ------------------------------------------------------------------------------
run_tvs_rf <- function(Y, X, max_iter = 300, ntree = NULL, rule = "median_ge", tau = 0.20) {
  t0 <- Sys.time()
  p <- ncol(X)
  if (is.null(ntree)) ntree <- if (is.factor(Y)) 85 else 75
  A <- rep(1, p)
  B <- rep(1, p)
  for (t in seq_len(max_iter)) {
    th <- stats::rbeta(p, A, B)
    S_t <- which(th > 0.5)
    if (length(S_t) == 0L) S_t <- which.max(th)
    rv <- eval_reward_rf(Y, X, S_t, ntree = ntree, rule = rule, tau = tau)
    A[S_t] <- A[S_t] + rv
    B[S_t] <- B[S_t] + (1 - rv)
  }
  prob <- A / (A + B)
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(prob = prob, selected = which(prob > 0.5), time = elapsed)
}

run_tvs_bart <- function(Y, X, max_iter = 300, niter = 200, ntree = 10) {
  t0 <- Sys.time()
  p <- ncol(X)
  A <- rep(1, p)
  B <- rep(1, p)
  for (t in seq_len(max_iter)) {
    th <- stats::rbeta(p, A, B)
    S_t <- which(th > 0.5)
    if (length(S_t) == 0L) S_t <- which.max(th)
    rv <- tryCatch({
      invisible(capture.output(
        fit <- BART::wbart(x.train = X[, S_t, drop = FALSE], y.train = Y,
                           ndpost = 1, nskip = niter, ntree = ntree, printevery = 100000)
      ))
      as.numeric(fit$varcount[1, ] > 0)
    }, error = function(e) rep(0, length(S_t)))
    A[S_t] <- A[S_t] + rv
    B[S_t] <- B[S_t] + (1 - rv)
  }
  prob <- A / (A + B)
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(prob = prob, selected = which(prob > 0.5), time = elapsed)
}

run_rf_standalone <- function(Y, X, ntree = NULL, rule = "centered_tau", tau = 0.20) {
  t0 <- Sys.time()
  if (is.null(ntree)) ntree <- if (is.factor(Y)) 85 else 75
  rf <- randomForest::randomForest(x = X, y = Y, ntree = ntree, importance = TRUE)
  imp <- randomForest::importance(rf, type = 1, scale = TRUE)
  if (is.matrix(imp)) imp <- as.numeric(imp[, 1])
  rv <- binarize_importance(imp, rule = rule, tau = tau)
  sel <- which(rv == 1)
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sel, time = elapsed)
}

run_bart_standalone <- function(Y, X, niter = 300, ntree = 20, sparse = FALSE) {
  t0 <- Sys.time()
  invisible(capture.output(
    fit <- BART::wbart(x.train = X, y.train = Y, ndpost = niter, ntree = ntree,
                       sparse = sparse, printevery = 100000)
  ))
  imp <- if (!is.null(fit$varcount.mean)) as.numeric(fit$varcount.mean) else colMeans(fit$varcount)
  sel <- which(imp >= 1)
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sel, time = elapsed)
}

run_lasso <- function(Y, X, s_rule = "lambda.min") {
  t0 <- Sys.time()
  cv_fit <- glmnet::cv.glmnet(X, Y, alpha = 1, family = "gaussian")
  beta <- as.numeric(stats::coef(cv_fit, s = s_rule))[-1]
  sel <- which(abs(beta) > 1e-8)
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sel, time = elapsed)
}

run_sslasso <- function(Y, X) {
  t0 <- Sys.time()
  sel <- tryCatch({
    fit <- SSLASSO::SSLASSO(X, Y, lambda0 = seq(0.1, 100, length = 10), lambda1 = 0.1)
    beta <- fit$beta[, ncol(fit$beta)]
    which(abs(beta) > 1e-8)
  }, error = function(e) integer(0))
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sel, time = elapsed)
}

run_sis_oracle <- function(Y, X, k = 5) {
  t0 <- Sys.time()
  cors <- abs(as.numeric(stats::cor(X, Y)))
  cors[is.na(cors)] <- 0
  sel <- order(cors, decreasing = TRUE)[seq_len(k)]
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sort(sel), time = elapsed)
}

run_sis_bic <- function(Y, X) {
  t0 <- Sys.time()
  sel <- tryCatch({
    invisible(capture.output(
      fit <- SIS::SIS(X, Y, family = "gaussian", penalty = "lasso", tune = "bic", iter = FALSE)
    ))
    as.integer(fit$ix)
  }, error = function(e) integer(0))
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sort(unique(sel)), time = elapsed)
}

run_l1_lr <- function(Y, X, s_rule = "lambda.min") {
  t0 <- Sys.time()
  sel <- tryCatch({
    cv_fit <- glmnet::cv.glmnet(X, Y, alpha = 1, family = "multinomial", maxit = 1e5)
    coefs <- stats::coef(cv_fit, s = s_rule)
    nz <- Reduce(`|`, lapply(coefs, function(m) abs(as.numeric(m)[-1]) > 1e-8))
    which(nz)
  }, error = function(e) integer(0))
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  list(selected = sel, time = elapsed)
}

# ------------------------------------------------------------------------------
# 5. Unified Evaluation & Formatting Helpers
# ------------------------------------------------------------------------------
compute_metrics <- function(selected, true_idx = 1:5, time_sec = NA_real_, iters = NA_real_) {
  sel <- unique(as.integer(selected))
  TP <- length(intersect(sel, true_idx))
  FP <- length(setdiff(sel, true_idx))
  FN <- length(setdiff(true_idx, sel))
  prec <- if ((TP + FP) > 0) TP / (TP + FP) else 0
  rec <- TP / length(true_idx)
  f1 <- if ((prec + rec) > 0) 2 * prec * rec / (prec + rec) else 0
  fdp <- if ((TP + FP) > 0) FP / (TP + FP) else 0
  ham <- FP + FN
  c(FDP = fdp, Precision = prec, Recall = rec, F1 = f1,
    Hamming = ham, Size = length(sel), Time = time_sec, Iters = iters)
}

fmt_ms <- function(m, s, digits = 3) {
  sprintf(paste0("%.", digits, "f +/- %.", digits, "f"), m, s)
}
