\name{REVS-methods}
\alias{REVS-methods}
\alias{print.REVS}
\alias{summary.REVS}
\alias{plot.REVS}
\title{S3 Methods for REVS Objects}
\usage{
\method{print}{REVS}(x, ...)

\method{summary}{REVS}(object, ...)

\method{plot}{REVS}(x, ...)
}
\arguments{
\item{x, object}{An object of class \code{"REVS"}.}

\item{...}{Additional arguments passed to underlying methods.}
}
\value{
\code{print.REVS} invisibly returns \code{x}; \code{summary.REVS} invisibly returns a data frame of the top ranked features; \code{plot.REVS} invisibly returns the selected variable indices.
}
\description{
Print, summarize, and plot objects of class \code{"REVS"}.
}
