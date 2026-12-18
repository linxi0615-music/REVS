\name{rank_features}
\alias{rank_features}
\title{Rank All Candidate Features}
\usage{
rank_features(result, top_k = NULL, names = FALSE)
}
\arguments{
\item{result}{An object of class \code{"REVS"} returned by \code{\link{REVS}}.}

\item{top_k}{Optional positive integer; if provided, returns only the top \code{top_k} ranked features.}

\item{names}{Logical; if \code{TRUE}, returns variable names instead of integer column indices (default \code{FALSE}).}
}
\value{
An integer vector of column indices (or character vector if \code{names = TRUE}).
}
\description{
Returns all \eqn{p} candidate features ordered from most to least relevant, sorting by posterior inclusion probability (rounded to two decimal places) and breaking near-ties by average normalized importance \code{mean_imp}.
}
\examples{
set.seed(2026)
X <- matrix(runif(120 * 20), 120, 20)
Y <- 10 * X[, 1] + 5 * X[, 2] + rnorm(120)
fit <- REVS(Y, X, topq = 5, max_iter = 15, ntree = 40)
rank_features(fit, top_k = 5)
}
