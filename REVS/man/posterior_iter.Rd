\name{posterior_iter}
\alias{posterior_iter}
\title{Extract Posterior Inclusion Probabilities at a Specific Iteration}
\usage{
posterior_iter(result, iter)
}
\arguments{
\item{result}{An object of class \code{"REVS"} returned by \code{\link{REVS}}.}

\item{iter}{Integer iteration index in \code{1..result$iterations}.}
}
\value{
A named numeric vector of length \eqn{p}.
}
\description{
Computes the posterior inclusion probability vector \eqn{\hat{\theta}(t)} at iteration \code{iter} from a fitted \code{"REVS"} object created with \code{store_path = TRUE}.
}
\examples{
set.seed(2026)
X <- matrix(runif(120 * 20), 120, 20)
Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
posterior_iter(fit, 10)
}
