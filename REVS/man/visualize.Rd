\name{visualize}
\alias{visualize}
\title{Visualize REVS Posterior Inclusion Probability Trajectories}
\usage{
visualize(
  result,
  col = NULL,
  threshold = 0.5,
  main = "REVS: Inclusion Probability Trajectories",
  ...
)
}
\arguments{
\item{result}{An object of class \code{"REVS"} returned by \code{\link{REVS}}.}

\item{col}{Optional vector of line colors of length \eqn{p}. If \code{NULL}, selected variables are drawn in steel blue and unselected variables in light gray.}

\item{threshold}{Numeric horizontal reference threshold (default \code{0.5}).}

\item{main}{Character plot title.}

\item{...}{Additional graphical arguments passed to \code{\link[graphics]{plot}}.}
}
\value{
Invisibly returns the selected variable indices.
}
\description{
Plots the evolution of posterior inclusion probabilities \eqn{\hat{\theta}_j(t)} across iterations for a fitted \code{"REVS"} object (requires \code{store_path = TRUE}), highlighting selected variables above the \code{0.5} median probability model threshold.
}
\examples{
set.seed(2026)
X <- matrix(runif(120 * 20), 120, 20)
Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
visualize(fit)
}
