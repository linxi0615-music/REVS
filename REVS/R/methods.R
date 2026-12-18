#' Extract Final Posterior Inclusion Probabilities
#'
#' Computes the final posterior inclusion probability \eqn{\hat{\theta}_j(T)}
#' for each candidate variable from a fitted \code{"REVS"} object.
#'
#' @param result An object of class \code{"REVS"} returned by \code{\link{REVS}}.
#'
#' @return A named numeric vector of length \eqn{p} with values in \eqn{(0, 1)}.
#' @export
#' @examples
#' set.seed(2026)
#' X <- matrix(runif(120 * 20), 120, 20)
#' Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
#' fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
#' posterior(fit)
posterior <- function(result) {
  if (!inherits(result, "REVS")) {
    stop("'result' must be an object of class 'REVS'.")
  }
  result$prob
}

#' Extract Posterior Inclusion Probabilities at a Specific Iteration
#'
#' Computes the posterior inclusion probability vector \eqn{\hat{\theta}(t)} at
#' iteration \code{iter} from a fitted \code{"REVS"} object created with
#' \code{store_path = TRUE}.
#'
#' @param result An object of class \code{"REVS"} returned by \code{\link{REVS}}.
#' @param iter Integer iteration index in \code{1..result$iterations}.
#'
#' @return A named numeric vector of length \eqn{p}.
#' @export
#' @examples
#' set.seed(2026)
#' X <- matrix(runif(120 * 20), 120, 20)
#' Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
#' fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
#' posterior_iter(fit, 10)
posterior_iter <- function(result, iter) {
  if (!inherits(result, "REVS")) {
    stop("'result' must be an object of class 'REVS'.")
  }
  if (is.null(result$A_path) || is.null(result$B_path)) {
    stop("Posterior trajectory not stored; re-run REVS() with store_path = TRUE.")
  }
  iter <- as.integer(iter)
  if (length(iter) != 1L || is.na(iter) || iter < 1L || iter > ncol(result$A_path)) {
    stop("'iter' must be an integer between 1 and ", ncol(result$A_path), ".")
  }
  prob <- result$A_path[, iter] / (result$A_path[, iter] + result$B_path[, iter])
  names(prob) <- result$var_names
  prob
}

#' Extract Selected Variables
#'
#' Returns the indices or names of variables whose posterior inclusion
#' probability exceeds \code{threshold} (default \code{0.5}, corresponding to
#' the median probability model).
#'
#' @param result An object of class \code{"REVS"} returned by \code{\link{REVS}}.
#' @param threshold Numeric inclusion probability cutoff in \eqn{(0, 1)}
#'   (default \code{0.5}).
#' @param names Logical; if \code{TRUE}, returns variable names instead of
#'   integer column indices (default \code{FALSE}).
#'
#' @return An integer vector of column indices (or character vector of variable
#'   names if \code{names = TRUE}).
#' @export
#' @examples
#' set.seed(2026)
#' X <- matrix(runif(120 * 20), 120, 20)
#' Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
#' fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
#' selected(fit)
#' selected(fit, names = TRUE)
selected <- function(result, threshold = 0.5, names = FALSE) {
  if (!inherits(result, "REVS")) {
    stop("'result' must be an object of class 'REVS'.")
  }
  idx <- unname(which(result$prob > threshold))
  if (isTRUE(names)) {
    return(result$var_names[idx])
  }
  idx
}

#' Rank All Candidate Features
#'
#' Returns all \eqn{p} candidate features ordered from most to least relevant,
#' sorting by posterior inclusion probability (rounded to two decimal places)
#' and breaking near-ties by average normalized importance \code{mean_imp}.
#'
#' @param result An object of class \code{"REVS"} returned by \code{\link{REVS}}.
#' @param top_k Optional positive integer; if provided, returns only the top
#'   \code{top_k} ranked features.
#' @param names Logical; if \code{TRUE}, returns variable names instead of
#'   integer column indices (default \code{FALSE}).
#'
#' @return An integer vector of column indices (or character vector if
#'   \code{names = TRUE}).
#' @export
#' @examples
#' set.seed(2026)
#' X <- matrix(runif(120 * 20), 120, 20)
#' Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
#' fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
#' rank_features(fit, top_k = 5)
rank_features <- function(result, top_k = NULL, names = FALSE) {
  if (!inherits(result, "REVS")) {
    stop("'result' must be an object of class 'REVS'.")
  }
  ord <- result$ranking
  if (!is.null(top_k)) {
    top_k <- min(as.integer(top_k), length(ord))
    ord <- ord[seq_len(top_k)]
  }
  if (isTRUE(names)) {
    return(result$var_names[ord])
  }
  ord
}

#' Visualize REVS Posterior Inclusion Probability Trajectories
#'
#' Plots the evolution of posterior inclusion probabilities \eqn{\hat{\theta}_j(t)}
#' across iterations for a fitted \code{"REVS"} object (requires
#' \code{store_path = TRUE}), highlighting selected variables above the
#' \code{0.5} median probability model threshold.
#'
#' @param result An object of class \code{"REVS"} returned by \code{\link{REVS}}.
#' @param col Optional vector of line colors of length \eqn{p}. If \code{NULL},
#'   selected variables are drawn in steel blue/red and unselected variables in
#'   light gray.
#' @param threshold Numeric horizontal reference threshold (default \code{0.5}).
#' @param main Character plot title.
#' @param ... Additional graphical arguments passed to \code{\link[graphics]{plot}}.
#'
#' @return Invisibly returns the selected variable indices.
#' @export
#' @examples
#' set.seed(2026)
#' X <- matrix(runif(120 * 20), 120, 20)
#' Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
#' fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
#' visualize(fit)
visualize <- function(result, col = NULL, threshold = 0.5,
                      main = "REVS: Inclusion Probability Trajectories", ...) {
  if (!inherits(result, "REVS")) {
    stop("'result' must be an object of class 'REVS'.")
  }
  if (is.null(result$A_path) || is.null(result$B_path) || ncol(result$A_path) == 0L) {
    stop("Posterior trajectory not available; run REVS() with store_path = TRUE.")
  }

  prob_mat <- result$A_path / (result$A_path + result$B_path)
  p <- nrow(prob_mat)
  T_tot <- ncol(prob_mat)
  sel <- which(prob_mat[, T_tot] > threshold)

  if (is.null(col)) {
    col <- rep("gray75", p)
    if (length(sel) > 0L) {
      col[sel] <- "#0072B2"
    }
  } else if (length(col) < p) {
    col <- rep(col, length.out = p)
  }

  graphics::plot(
    x = c(1, T_tot * 1.06), y = c(0, 1), type = "n",
    xlab = "Iteration", ylab = "Posterior Inclusion Probability",
    main = main, ...
  )

  # Draw unselected trajectories first, then selected trajectories on top
  unsel <- setdiff(seq_len(p), sel)
  for (j in unsel) {
    graphics::lines(seq_len(T_tot), prob_mat[j, ], col = col[j], lwd = 0.8)
  }
  for (j in sel) {
    graphics::lines(seq_len(T_tot), prob_mat[j, ], col = col[j], lwd = 2.0)
  }

  graphics::abline(h = threshold, lty = 2, lwd = 1.5, col = "firebrick")

  if (length(sel) > 0L) {
    y_lab <- prob_mat[sel, T_tot]
    ord_y <- order(y_lab)
    y_adj <- y_lab[ord_y]
    min_gap <- 0.045
    if (length(y_adj) > 1L) {
      for (k in seq(2L, length(y_adj))) {
        if (y_adj[k] - y_adj[k - 1L] < min_gap) {
          y_adj[k] <- y_adj[k - 1L] + min_gap
        }
      }
      if (max(y_adj) > 0.99) {
        shift <- max(y_adj) - 0.99
        y_adj <- y_adj - shift
      }
    }
    y_final <- numeric(length(sel))
    y_final[ord_y] <- y_adj
    graphics::text(
      x = T_tot, y = y_final,
      labels = result$var_names[sel],
      pos = 4, cex = 0.75, col = "#0072B2"
    )
  }

  invisible(sel)
}

#' S3 Methods for REVS Objects
#'
#' Print, summarize, and plot objects of class \code{"REVS"}.
#'
#' @param x,object An object of class \code{"REVS"}.
#' @param ... Additional arguments passed to underlying methods.
#'
#' @name REVS-methods
#' @export
print.REVS <- function(x, ...) {
  cat("REVS Variable Selection Fit\n")
  cat("  Evaluator   :", toupper(x$evaluator), "\n")
  cat("  Features (p):", length(x$prob), "\n")
  cat("  Iterations  :", x$iterations,
      if (x$converged) "(converged via anytime stopping)" else "(reached max_iter)", "\n")
  cat("  Runtime     :", sprintf("%.2f sec", x$time), "\n")
  cat("  Selected (prob > 0.5):", length(x$selected), "\n")
  if (length(x$selected) > 0L) {
    cat("   ", paste(x$var_names[x$selected], collapse = ", "), "\n")
  }
  invisible(x)
}

#' @rdname REVS-methods
#' @export
summary.REVS <- function(object, ...) {
  top_n <- min(10L, length(object$prob))
  ord <- object$ranking[seq_len(top_n)]
  tab <- data.frame(
    Variable = object$var_names[ord],
    Index = ord,
    PostProb = round(object$prob[ord], 4L),
    MeanNormImp = round(object$mean_imp[ord], 4L),
    N_obs = object$N_obs[ord],
    Selected = object$prob[ord] > 0.5,
    row.names = NULL,
    stringsAsFactors = FALSE
  )
  cat("REVS Summary (Top", top_n, "Ranked Features)\n")
  print(tab, row.names = FALSE)
  invisible(tab)
}

#' @rdname REVS-methods
#' @export
plot.REVS <- function(x, ...) {
  visualize(x, ...)
}
