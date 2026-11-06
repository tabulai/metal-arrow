# H2O group-by expressions from duckdblabs/db-benchmark, datatable/groupby-datatable.R.
# Usage: Rscript --vanilla bench/h2o_dt.R input.csv q1 5 output.csv
suppressPackageStartupMessages(library(data.table))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) stop("Expected input.csv query repetitions output.csv")
query <- tolower(args[[2L]])
repetitions <- as.integer(args[[3L]])
stopifnot(!is.na(repetitions), repetitions >= 1L)

# Use all available OpenMP threads and factor-encode strings at load time as upstream.
setDTthreads(0L)
x <- fread(args[[1L]], stringsAsFactors = TRUE, na.strings = "", showProgress = FALSE)
run_query <- switch(
  query,
  q1 = function() x[, .(v1 = sum(v1, na.rm = TRUE)), by = id1],
  q2 = function() x[, .(v1 = sum(v1, na.rm = TRUE)), by = .(id1, id2)],
  q3 = function() x[, .(v1 = sum(v1, na.rm = TRUE), v3 = mean(v3, na.rm = TRUE)), by = id3],
  q4 = function() x[, lapply(.SD, mean, na.rm = TRUE), by = id4, .SDcols = v1:v3],
  q5 = function() x[, lapply(.SD, sum, na.rm = TRUE), by = id6, .SDcols = v1:v3],
  q7 = function() x[, .(range_v1_v2 = max(v1, na.rm = TRUE) - min(v2, na.rm = TRUE)), by = id3],
  q8 = function() x[order(-v3, na.last = NA), .(v3 = head(v3, 2L)), by = id6],
  q10 = function() x[, .(v3 = sum(v3, na.rm = TRUE), count = .N), by = id1:id6],
  stop("Unknown query: ", query)
)

times_ms <- numeric(repetitions + 1L)
for (i in seq_along(times_ms)) {
  if (i > 1L) rm(result)
  gc()
  start <- Sys.time()
  result <- run_query()
  times_ms[[i]] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
}
fwrite(result, file = args[[4L]])
thread_info <- capture.output(threads <- getDTthreads(verbose = TRUE))
record <- list(
  samples_ms = I(times_ms[-1L]),
  warmup_ms = times_ms[[1L]],
  version = as.character(packageVersion("data.table")),
  threads = threads,
  thread_info = thread_info[[1L]],
  r_version = R.version.string,
  rows = nrow(result)
)
cat(jsonlite::toJSON(record, auto_unbox = TRUE, digits = 12), "\n")
