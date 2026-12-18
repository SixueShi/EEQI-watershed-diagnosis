# The launcher supplies canonical, absolute paths from the unpacked location.
eeqi_path <- function(key) {
  value <- Sys.getenv(key)
  if (!nzchar(value)) stop("Use python run.py to start this workflow.")
  normalizePath(value, winslash = "/", mustWork = TRUE)
}
root <- eeqi_path("EEQI_ROOT")
work <- eeqi_path("EEQI_WORK")
frozen <- file.path(root, "results")
auth <- file.path(root, "data", "03_AUTHORITY_CONTRACTS")
processed <- file.path(root, "data", "02_PROCESSED_INDICATORS")
if (identical(root, work) || startsWith(paste0(work, "/"), paste0(root, "/"))) {
  stop("The output directory must be outside the archive.")
}
