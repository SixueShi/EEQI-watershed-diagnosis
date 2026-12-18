# Run explicitly with Rscript --vanilla code/install.R diagnostics or reproduce.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L || !args[[1]] %in% c("diagnostics", "reproduce")) {
  stop("Choose diagnostics or reproduce. See docs/INSTALL.md.")
}
lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib) || !dir.exists(lib) || file.access(lib, 2L) != 0) {
  stop("Set R_LIBS_USER to a dedicated, existing, writable directory first.")
}
lib <- normalizePath(lib, winslash = "/", mustWork = TRUE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 1200)
needed <- c("dplyr", "readr", "tibble", "tidyr", "stringr")
full <- identical(args[[1]], "reproduce")
if (full) {
  needed <- c(needed, "ggplot2", "ggrepel", "scales", "ggnewscale",
              "purrr", "data.table", "jsonlite", "Matrix", "rlang")
}
missing <- setdiff(needed, rownames(installed.packages()))
if (length(missing)) install.packages(missing, lib = lib)
if (full) {
  version_ok <- function() {
    "xgboost" %in% rownames(installed.packages()) &&
      identical(as.character(packageVersion("xgboost")), "1.7.11.1")
  }
  if (!version_ok()) {
    if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", lib = lib)
    remotes::install_version("xgboost", version = "1.7.11.1", type = "source",
                             upgrade = "never", lib = lib)
  }
  if (!version_ok()) stop("Install xgboost 1.7.11.1. Check the compiler log.")
  needed <- c(needed, "xgboost")
}
failed <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(failed)) stop("Could not load these R packages: ", paste(failed, collapse = ", "))
print(vapply(needed, function(p) as.character(packageVersion(p)), character(1)))
