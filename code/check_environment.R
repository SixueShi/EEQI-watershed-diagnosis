mode <- commandArgs(trailingOnly=TRUE)[1]
required <- c("dplyr", "readr", "tibble", "tidyr", "stringr")
if (mode == "reproduce") {
  required <- c(required, "ggplot2", "ggrepel", "scales", "ggnewscale", "purrr",
                "data.table", "jsonlite", "Matrix", "xgboost", "rlang")
}
missing <- required[!vapply(required, requireNamespace, logical(1), quietly=TRUE)]
if (length(missing)) stop("Missing packages: ",paste(missing, collapse=", "),". See docs/INSTALL.md")
versions <- vapply(required,function(x) as.character(packageVersion(x)),character(1))
if (mode=="reproduce" && versions[["xgboost"]]!="1.7.11.1") stop("Use R xgboost 1.7.11.1 as in docs/INSTALL.md")
write.csv(data.frame(package=c("R",required),version=c(as.character(getRversion()),versions)),
          file.path(Sys.getenv("EEQI_WORK"),"r_versions.csv"),row.names=FALSE)
print(sessionInfo())
