\name{posterior}
\alias{posterior}
\title{Extract Final Posterior Inclusion Probabilities}
\usage{
posterior(result)
}
\arguments{
\item{result}{An object of class \code{"REVS"} returned by \code{\link{REVS}}.}
}
\value{
A named numeric vector of length \eqn{p} with values in \eqn{(0, 1)}.
}
\description{
Computes the final posterior inclusion probability \eqn{\hat{\theta}_j(T)} for each candidate variable from a fitted \code{"REVS"} object.
}
\examples{
set.seed(2026)
X <- matrix(runif(120 * 20), 120, 20)
Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
posterior(fit)
}
