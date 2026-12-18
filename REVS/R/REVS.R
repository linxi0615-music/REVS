# Internal helper: baseline-adjusted (median-centered) max-normalized importance thresholding
#' @keywords internal
.binarize_importance <- function(imp, tau = 0.20) {
  imp <- as.numeric(imp)
  imp[!is.finite(imp)] <- 0
  k <- length(imp)
  if (k == 0L) {
    return(list(rv = numeric(0), norm_imp = numeric(0)))
  }
  if (k == 1L) {
    norm_imp <- if (imp[1L] > 0) 1 else 0
    return(list(rv = as.numeric(norm_imp >= tau), norm_imp = norm_imp))
  }
  med <- stats::median(imp)
  shifted <- pmax(imp - med, 0)
  mx <- max(shifted)
  if (!is.finite(mx) || mx <= 1e-12) {
    return(list(rv = rep(0, k), norm_imp = rep(0, k)))
  }
  norm_imp <- shifted / mx
  list(rv = as.numeric(norm_imp >= tau), norm_imp = norm_imp)
}

# Internal helper: Random Forest reward evaluator (regression & classification)
#' @keywords internal
.eval_reward_rf <- function(Y, X, idx, ntree, tau = 0.20) {
  k <- length(idx)
  if (k == 0L) {
    return(list(rv = numeric(0), norm_imp = numeric(0)))
  }
  X_sub <- X[, idx, drop = FALSE]
  fit <- randomForest::randomForest(x = X_sub, y = Y, ntree = ntree, importance = TRUE)
  imp_mat <- randomForest::importance(fit, type = 1, scale = TRUE)
  imp <- as.numeric(imp_mat[, 1L])
  .binarize_importance(imp, tau = tau)
}

# Internal helper: BART reward evaluator (continuous regression)
#' @keywords internal
.eval_reward_bart <- function(Y, X, idx, ntree = 10L, ndpost = 200L,
                              nskip = 100L, sparse = TRUE, tau = 0.20) {
  k <- length(idx)
  if (k == 0L) {
    return(list(rv = numeric(0), norm_imp = numeric(0)))
  }
  X_sub <- as.matrix(X[, idx, drop = FALSE])
  utils::capture.output(
    fit <- BART::wbart(
      x.train = X_sub,
      y.train = Y,
      ntree = ntree,
      ndpost = ndpost,
      nskip = nskip,
      sparse = sparse,
      printevery = 100000L
    )
  )
  imp <- as.numeric(fit$varcount.mean)
  .binarize_importance(imp, tau = tau)
}

#' Reinforced Exploration for Variable Selection (REVS)
#'
#' Runs the Reinforced Exploration for Variable Selection (REVS) algorithm,
#' formulating variable selection as a pure exploration problem in combinatorial
#' multi-armed bandits. Combines Beta-Bernoulli Bayesian updating with
#' UCB-augmented Gaussian reinforced exploration, unbiased merged immediate
#' evaluation, baseline-adjusted normalized importance thresholding, and an
#' anytime martingale confidence-calibrated stopping criterion.
#'
#' @param Y Response vector: numeric for regression, or factor for binary /
#'   multi-class classification (supported when \code{evaluator = "rf"}).
#' @param X Predictor matrix or data frame of dimension \eqn{n \times p}.
#' @param evaluator Character string specifying the base learner used to compute
#'   variable importance: \code{"rf"} (Random Forest, default; supports both
#'   regression and classification) or \code{"bart"} (BART via \code{BART::wbart};
#'   continuous regression only).
#' @param topq Integer working-subset capacity \eqn{q \ge 1} (default \code{10L}).
#'   Each non-stopping round evaluates at most \eqn{2q + 1} variables.
#' @param M_theta Integer number of independent UCB-augmented Gaussian sample
#'   sets drawn per round (default \code{6L}).
#' @param max_iter Integer maximum number of evaluation rounds \eqn{T_{\max}}
#'   (default \code{150L}).
#' @param delta Numeric target error probability \eqn{\delta \in (0, 1)} for the
#'   anytime martingale confidence radius and Gaussian variance factor (default
#'   \code{1e-3}).
#' @param h Numeric Gaussian exploration quantile parameter \eqn{h \in (0, 0.5)}
#'   (default \code{1e-3}).
#' @param tau Numeric baseline-adjusted normalized importance threshold
#'   \eqn{\tau \in (0, 1)} (default \code{0.20}).
#' @param ntree Optional integer number of trees for the base learner. If
#'   \code{NULL} (default), uses \code{75L} for RF regression, \code{85L} for
#'   RF classification, and \code{10L} for BART.
#' @param bart_niter Integer number of posterior draws (\code{ndpost}) for BART
#'   when \code{evaluator = "bart"} (default \code{200L}).
#' @param bart_nskip Integer number of burn-in iterations (\code{nskip}) for BART
#'   when \code{evaluator = "bart"} (default \code{100L}).
#' @param bart_sparse Logical; whether to use the Dirichlet sparsity prior in
#'   \code{BART::wbart} (default \code{TRUE}).
#' @param a Positive numeric Beta prior parameter \eqn{a_0} (default \code{1}).
#' @param b Positive numeric Beta prior parameter \eqn{b_0} (default \code{1}).
#' @param store_path Logical; if \code{TRUE} (default), stores the full
#'   \eqn{p \times T} posterior parameter trajectories \code{A_path} and
#'   \code{B_path} for use with \code{\link{visualize}} and
#'   \code{\link{posterior_iter}}.
#' @param verbose Logical; if \code{TRUE}, prints periodic progress messages
#'   (default \code{FALSE}).
#'
#' @return An object of S3 class \code{"REVS"} containing:
#' \describe{
#'   \item{\code{selected}}{Integer vector of selected feature indices under the
#'     median probability model \eqn{\{j : \hat{\theta}_j(T) > 0.5\}}.}
#'   \item{\code{prob}}{Numeric vector of length \eqn{p} giving final posterior
#'     inclusion probabilities \eqn{\hat{\theta}_j(T) = a_j(T) / (a_j(T) + b_j(T))}.}
#'   \item{\code{mean_imp}}{Numeric vector of length \eqn{p} giving average
#'     baseline-adjusted normalized importance across rounds in which each
#'     feature was evaluated.}
#'   \item{\code{ranking}}{Integer vector ordering all \eqn{p} features from most
#'     to least important (rounding \code{prob} to two decimal places and breaking
#'     near-ties by \code{mean_imp}).}
#'   \item{\code{A}, \code{B}}{Final Beta posterior parameter vectors of length \eqn{p}.}
#'   \item{\code{N_obs}}{Integer vector of length \eqn{p} recording exact evaluation
#'     counts \eqn{N_j(T)}.}
#'   \item{\code{A_path}, \code{B_path}}{Matrices of dimension \eqn{p \times T}
#'     recording posterior trajectories (or \code{NULL} if \code{store_path = FALSE}).}
#'   \item{\code{iterations}}{Integer number of completed evaluation rounds \eqn{T}.}
#'   \item{\code{converged}}{Logical indicating whether the anytime confidence
#'     stopping criterion \eqn{\mathcal{U}_{t-1} = \varnothing} triggered before
#'     \code{max_iter}.}
#'   \item{\code{time}}{Elapsed wall-clock runtime in seconds.}
#'   \item{\code{evaluator}}{Base learner used (\code{"rf"} or \code{"bart"}).}
#'   \item{\code{var_names}}{Character vector of feature names.}
#'   \item{\code{call}}{The matched function call.}
#' }
#'
#' @export
#' @examples
#' set.seed(2026)
#' n <- 120
#' p <- 30
#' X <- matrix(runif(n * p), nrow = n, ncol = p)
#' Y <- 10 * sin(pi * X[, 1] * X[, 2]) + 20 * (X[, 3] - 0.5)^2 +
#'      10 * X[, 4] + 5 * X[, 5] + rnorm(n)
#' fit <- REVS(Y, X, evaluator = "rf", topq = 10, max_iter = 25, ntree = 50)
#' print(fit)
#' selected(fit)
#' head(posterior(fit), 10)
REVS <- function(Y, X,
                 evaluator = c("rf", "bart"),
                 topq = 10L,
                 M_theta = 6L,
                 max_iter = 150L,
                 delta = 1e-3,
                 h = 1e-3,
                 tau = 0.20,
                 ntree = NULL,
                 bart_niter = 200L,
                 bart_nskip = 100L,
                 bart_sparse = TRUE,
                 a = 1,
                 b = 1,
                 store_path = TRUE,
                 verbose = FALSE) {
  cl <- match.call()
  evaluator <- match.arg(evaluator)

  if (is.data.frame(X)) {
    var_names <- colnames(X)
    X_mat <- X
  } else if (is.matrix(X)) {
    var_names <- colnames(X)
    X_mat <- X
  } else {
    stop("'X' must be a matrix or data.frame.")
  }

  n <- nrow(X_mat)
  p <- ncol(X_mat)
  if (length(Y) != n) {
    stop("Length of 'Y' (", length(Y), ") must match nrow(X) (", n, ").")
  }
  if (p < 1L) {
    stop("'X' must have at least one column.")
  }
  if (is.null(var_names)) {
    var_names <- paste0("V", seq_len(p))
    colnames(X_mat) <- var_names
  }

  if (evaluator == "bart") {
    if (is.factor(Y) || is.character(Y)) {
      stop("evaluator = 'bart' only supports continuous numeric Y; use evaluator = 'rf' for classification.")
    }
    if (!requireNamespace("BART", quietly = TRUE)) {
      stop("Package 'BART' is required when evaluator = 'bart'. Please install it via install.packages('BART').")
    }
    Y <- as.numeric(Y)
  } else {
    if (is.character(Y)) {
      Y <- as.factor(Y)
    }
  }

  topq <- as.integer(topq)
  M_theta <- as.integer(M_theta)
  max_iter <- as.integer(max_iter)
  if (topq < 1L || M_theta < 1L || max_iter < 1L) {
    stop("'topq', 'M_theta', and 'max_iter' must be positive integers.")
  }
  if (delta <= 0 || delta >= 1 || h <= 0 || h >= 0.5) {
    stop("'delta' must lie in (0, 1) and 'h' must lie in (0, 0.5).")
  }
  if (tau <= 0 || tau >= 1) {
    stop("'tau' must lie in (0, 1).")
  }
  if (a <= 0 || b <= 0) {
    stop("Prior parameters 'a' and 'b' must be strictly positive.")
  }

  if (is.null(ntree)) {
    if (evaluator == "bart") {
      ntree <- 10L
    } else {
      ntree <- if (is.factor(Y)) 85L else 75L
    }
  } else {
    ntree <- as.integer(ntree)
  }

  t0 <- Sys.time()
  topq_eff <- min(topq, p)

  A <- rep(as.numeric(a), p)
  B <- rep(as.numeric(b), p)
  N_obs <- rep(0L, p)
  imp_sum <- numeric(p)

  if (store_path) {
    A_path <- matrix(NA_real_, nrow = p, ncol = max_iter)
    B_path <- matrix(NA_real_, nrow = p, ncol = max_iter)
  } else {
    A_path <- NULL
    B_path <- NULL
  }

  phi_h <- stats::qnorm(1 - h)
  if (!is.finite(phi_h) || phi_h <= 0) phi_h <- 3
  log_I <- max(log(2), lchoose(p, topq_eff))

  final_iter <- max_iter
  converged <- FALSE

  for (t in seq_len(max_iter)) {
    Ni_post <- A + B
    theta_hat <- A / Ni_post

    # Anytime martingale confidence radius & uncertain set U_{t-1}
    n_safe <- pmax(N_obs, 1L)
    r_bar <- ifelse(N_obs > 0L, (A - a) / n_safe, 0.5)
    rad <- ifelse(N_obs > 0L,
                  sqrt(log(4 * p * (as.numeric(n_safe)^2) / delta) / (2 * n_safe)),
                  Inf)
    uncertain <- which(N_obs == 0L | abs(r_bar - 0.5) <= rad)

    if (length(uncertain) == 0L) {
      final_iter <- t - 1L
      converged <- TRUE
      if (verbose) {
        message(sprintf("REVS converged at round %d (uncertain set empty).", final_iter))
      }
      break
    }

    # Anchor working subset S_t (uniform random tie-breaking)
    S_hat <- order(theta_hat + stats::runif(p, 0, 1e-12),
                   decreasing = TRUE)[seq_len(topq_eff)]

    # UCB-augmented Gaussian reinforced exploration (M_theta sample sets)
    L1t <- log(12) + 2 * log_I + 2 * log(t) - log(delta)
    C_t <- L1t / (phi_h^2 + 1e-8)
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

    # Unbiased merged immediate evaluation pool (size <= 2q + 1)
    eval_idx <- union(union(S_hat, S_tilde_star), pull_idx)

    if (evaluator == "rf") {
      ev_res <- .eval_reward_rf(Y, X_mat, eval_idx, ntree = ntree, tau = tau)
    } else {
      ev_res <- .eval_reward_bart(Y, X_mat, eval_idx, ntree = ntree,
                                  ndpost = as.integer(bart_niter),
                                  nskip = as.integer(bart_nskip),
                                  sparse = bart_sparse, tau = tau)
    }

    rv <- ev_res$rv
    A[eval_idx] <- A[eval_idx] + rv
    B[eval_idx] <- B[eval_idx] + (1 - rv)
    N_obs[eval_idx] <- N_obs[eval_idx] + 1L
    imp_sum[eval_idx] <- imp_sum[eval_idx] + ev_res$norm_imp

    if (store_path) {
      A_path[, t] <- A
      B_path[, t] <- B
    }

    if (verbose && (t %% 25L == 0L || t == max_iter)) {
      message(sprintf("REVS round %d/%d | |U| = %d | selected = %d",
                      t, max_iter, length(uncertain), sum(A / (A + B) > 0.5)))
    }
  }

  if (store_path) {
    if (final_iter > 0L) {
      A_path <- A_path[, seq_len(final_iter), drop = FALSE]
      B_path <- B_path[, seq_len(final_iter), drop = FALSE]
      rownames(A_path) <- var_names
      rownames(B_path) <- var_names
    } else {
      A_path <- matrix(numeric(0), nrow = p, ncol = 0L)
      B_path <- matrix(numeric(0), nrow = p, ncol = 0L)
      rownames(A_path) <- var_names
      rownames(B_path) <- var_names
    }
  }

  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  prob <- A / (A + B)
  mean_imp <- ifelse(N_obs > 0L, imp_sum / pmax(N_obs, 1L), 0)
  names(prob) <- var_names
  names(mean_imp) <- var_names
  names(A) <- var_names
  names(B) <- var_names
  names(N_obs) <- var_names

  sel <- which(prob > 0.5)
  ranking <- order(round(prob, 2L), mean_imp, prob,
                   stats::runif(p, 0, 1e-12), decreasing = TRUE)

  res <- list(
    selected = unname(sel),
    prob = prob,
    mean_imp = mean_imp,
    ranking = ranking,
    A = A,
    B = B,
    N_obs = N_obs,
    A_path = A_path,
    B_path = B_path,
    iterations = final_iter,
    converged = converged,
    time = elapsed,
    evaluator = evaluator,
    var_names = var_names,
    call = cl
  )
  class(res) <- "REVS"
  res
}
