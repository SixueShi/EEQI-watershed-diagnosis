# Combine the 63 transformed source predictors with WC using
# log1p followed by min-max transformation.
source(file.path(Sys.getenv("EEQI_ROOT"),"code","paths.R"),encoding="UTF-8")
p <- file.path(processed,"indicator_model")
candidate <- read.csv(file.path(p,"01_local_candidate_64.csv"))$predictor
d <- read.csv(file.path(p,"candidate_63_base.csv"),check.names=FALSE)
wc <- read.csv(file.path(processed,"ecological_functioning/Ecology.csv"))
stopifnot(length(candidate)==64L,!anyDuplicated(candidate),nrow(d)==187L,nrow(wc)==187L,
          !anyDuplicated(d$HydroID),!anyDuplicated(wc$HydroID),setequal(d$HydroID,wc$HydroID),
          setequal(setdiff(candidate,"WC"),setdiff(names(d),"HydroID")))
x <- log1p(wc$WC[match(d$HydroID,wc$HydroID)])
stopifnot(all(is.finite(x)),max(x)>min(x))
d$WC <- (x-min(x))/(max(x)-min(x))
d <- d[,c("HydroID",candidate)]
out <- file.path(work,"06_MODEL_INPUTS/indicator_model")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
# readr preserves the numeric precision of historical transformed values.
readr::write_csv(d,file.path(out,"candidate_64_current.csv"))
cat("Rebuilt 64 candidate columns; WC transformed; all 187 IDs.\n")
