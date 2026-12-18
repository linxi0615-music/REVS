\name{REVS}
\alias{REVS}
\title{Reinforced Exploration for Variable Selection (REVS)}
\usage{
REVS(
  Y,
  X,
  evaluator = c("rf", "bart"),
  topq = 10L,
  M_theta = 6L,
  max_iter = 150L,
  delta = 1e-3,
  h = 1e-3,
  tau = 0.2,
  ntree = NULL,
  bart_niter = 200L,
  bart_nskip = 100L,
  bart_sparse = TRUE,
  a = 1,
  b = 1,
  store_path = TRUE,
  verbose = FALSE
)
}
\arguments{
\item{Y}{Response vector: numeric for continuous regression, or factor for binary / multi-class classification (supported when \code{evaluator = "rf"}).}

\item{X}{Predictor matrix or data frame of dimension \eqn{n \times p}.}

\item{evaluator}{Character string specifying the base learner used to compute variable importance: \code{"rf"} (Random Forest, default; supports both regression and classification) or \code{"bart"} (BART via \code{BART::wbart}; continuous regression only).}

\item{topq}{Integer working-subset capacity \eqn{q \ge 1} (default \code{10L}). Each non-stopping round evaluates at most \eqn{2q + 1} variables.}

\item{M_theta}{Integer number of independent UCB-augmented Gaussian sample sets drawn per round (default \code{6L}).}

\item{max_iter}{Integer maximum number of evaluation rounds \eqn{T_{\max}} (default \code{150L}).}

\item{delta}{Numeric target error probability \eqn{\delta \in (0, 1)} for the anytime martingale confidence radius and Gaussian variance factor (default \code{1e-3}).}

\item{h}{Numeric Gaussian exploration quantile parameter \eqn{h \in (0, 0.5)} (default \code{1e-3}).}

\item{tau}{Numeric baseline-adjusted normalized importance threshold \eqn{\tau \in (0, 1)} (default \code{0.20}).}

\item{ntree}{Optional integer number of trees for the base learner. If \code{NULL} (default), uses \code{75L} for RF regression, \code{85L} for RF classification, and \code{10L} for BART.}

\item{bart_niter}{Integer number of posterior draws (\code{ndpost}) for BART when \code{evaluator = "bart"} (default \code{200L}).}

\item{bart_nskip}{Integer number of burn-in iterations (\code{nskip}) for BART when \code{evaluator = "bart"} (default \code{100L}).}

\item{bart_sparse}{Logical; whether to use the Dirichlet sparsity prior in \code{BART::wbart} (default \code{TRUE}).}

\item{a}{Positive numeric Beta prior parameter \eqn{a_0} (default \code{1}).}

\item{b}{Positive numeric Beta prior parameter \eqn{b_0} (default \code{1}).}

\item{store_path}{Logical; if \code{TRUE} (default), stores the full \eqn{p \times T} posterior parameter trajectories \code{A_path} and \code{B_path} for use with \code{\link{visualize}} and \code{\link{posterior_iter}}.}

\item{verbose}{Logical; if \code{TRUE}, prints periodic progress messages (default \code{FALSE}).}
}
\value{
An object of S3 class \code{"REVS"} containing:
\describe{
  \item{\code{selected}}{Integer vector of selected feature indices under the median probability model \eqn{\{j : \hat{\theta}_j(T) > 0.5\}}.}
  \item{\code{prob}}{Named numeric vector of length \eqn{p} giving final posterior inclusion probabilities.}
  \item{\code{mean_imp}}{Named numeric vector of length \eqn{p} giving average baseline-adjusted normalized importance across rounds in which each feature was evaluated.}
  \item{\code{ranking}}{Integer vector ordering all \eqn{p} features from most to least important.}
  \item{\code{A}, \code{B}}{Final Beta posterior parameter vectors of length \eqn{p}.}
  \item{\code{N_obs}}{Integer vector of exact evaluation counts \eqn{N_j(T)}.}
  \item{\code{A_path}, \code{B_path}}{Matrices of dimension \eqn{p \times T} recording posterior trajectories (or \code{NULL} if \code{store_path = FALSE}).}
  \item{\code{iterations}}{Integer number of completed evaluation rounds \eqn{T}.}
  \item{\code{converged}}{Logical indicating whether the anytime confidence stopping criterion triggered before \code{max_iter}.}
  \item{\code{time}}{Elapsed wall-clock runtime in seconds.}
  \item{\code{evaluator}}{Base learner used (\code{"rf"} or \code{"bart"}).}
  \item{\code{var_names}}{Character vector of feature names.}
  \item{\code{call}}{The matched function call.}
}
}
\description{
Runs the Reinforced Exploration for Variable Selection (REVS) algorithm, formulating variable selection as a pure exploration problem in combinatorial multi-armed bandits. Combines Beta-Bernoulli Bayesian updating with UCB-augmented Gaussian reinforced exploration, unbiased merged immediate evaluation, baseline-adjusted normalized importance thresholding, and an anytime martingale confidence-calibrated stopping criterion.
}
\examples{
set.seed(2026)
n <- 120
p <- 30
X <- matrix(runif(n * p), nrow = n, ncol = p)
Y <- 10 * sin(pi * X[, 1] * X[, 2]) + 20 * (X[, 3] - 0.5)^2 +
     10 * X[, 4] + 5 * X[, 5] + rnorm(n)
fit <- REVS(Y, X, evaluator = "rf", topq = 10, max_iter = 25, ntree = 50)
print(fit)
selected(fit)
head(posterior(fit), 10)
}
