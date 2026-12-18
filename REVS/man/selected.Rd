\name{selected}
\alias{selected}
\title{Extract Selected Variables}
\usage{
selected(result, threshold = 0.5, names = FALSE)
}
\arguments{
\item{result}{An object of class \code{"REVS"} returned by \code{\link{REVS}}.}

\item{threshold}{Numeric inclusion probability cutoff in \eqn{(0, 1)} (default \code{0.5}).}

\item{names}{Logical; if \code{TRUE}, returns variable names instead of integer column indices (default \code{FALSE}).}
}
\value{
An integer vector of column indices (or character vector of variable names if \code{names = TRUE}).
}
\description{
Returns the indices or names of variables whose posterior inclusion probability exceeds \code{threshold} (default \code{0.5}, corresponding to the median probability model).
}
\examples{
set.seed(2026)
X <- matrix(runif(120 * 20), 120, 20)
Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
selected(fit)
selected(fit, names = TRUE)
}
