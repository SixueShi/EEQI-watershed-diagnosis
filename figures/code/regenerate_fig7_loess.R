args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript regenerate_fig7_loess.R <Fig7_dependence_long.csv> <Fig7_smooth_curves.csv>")
}

input_path <- args[[1L]]
output_path <- args[[2L]]

panel_order <- c("C_Sin", "C_Sto", "ES_PD", "PS_AI", "ES_LPI", "PS_LPI")
dat <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
names(dat) <- sub("^\\ufeff", "", names(dat))
if (length(names(dat)) >= 1L && grepl("HydroID$", names(dat)[[1L]])) names(dat)[[1L]] <- "HydroID"
required <- c("HydroID", "indicator", "normalized_value", "signed_SHAP")
if (!all(required %in% names(dat))) stop("Fig7 dependence input schema differs")
if (nrow(dat) != 187L * 6L) stop("Fig7 dependence input is not 187 x 6")
if (!identical(sort(unique(dat$indicator)), sort(panel_order))) stop("Fig7 indicator set differs")
if (any(!is.finite(dat$normalized_value)) || any(!is.finite(dat$signed_SHAP))) {
  stop("Non-finite dependence values")
}

smooth_one <- function(indicator_name) {
  d <- dat[dat$indicator == indicator_name, , drop = FALSE]
  d <- d[order(suppressWarnings(as.numeric(d$HydroID)), d$HydroID), , drop = FALSE]
  if (nrow(d) != 187L || anyDuplicated(d$HydroID)) stop(paste("Panel n differs:", indicator_name))

  fit <- stats::loess(
    signed_SHAP ~ normalized_value,
    data = d,
    span = 0.75,
    degree = 2L,
    family = "gaussian",
    control = stats::loess.control(surface = "interpolate")
  )
  grid_x <- seq(min(d$normalized_value), max(d$normalized_value), length.out = 250L)
  pred <- stats::predict(
    fit,
    newdata = data.frame(normalized_value = grid_x),
    se = TRUE
  )
  critical <- stats::qt(0.975, df = pred$df)
  data.frame(
    indicator = indicator_name,
    x_normalized = grid_x,
    fitted_SHAP = as.numeric(pred$fit),
    fitted_lower = as.numeric(pred$fit - critical * pred$se.fit),
    fitted_upper = as.numeric(pred$fit + critical * pred$se.fit),
    standard_error = as.numeric(pred$se.fit),
    df = pred$df,
    method = "LOESS",
    formula = "signed_SHAP ~ normalized_value",
    span = 0.75,
    degree = 2L,
    family = "gaussian",
    surface = "interpolate",
    confidence_level = 0.95,
    n_fitted = nrow(d),
    stringsAsFactors = FALSE
  )
}

out <- do.call(rbind, lapply(panel_order, smooth_one))
if (nrow(out) != 1500L) stop("Fig7 smoothing output is not 6 x 250")
if (any(!is.finite(out$fitted_SHAP)) || any(!is.finite(out$fitted_lower)) || any(!is.finite(out$fitted_upper))) {
  stop("Non-finite LOESS output")
}

write.csv(out, output_path, row.names = FALSE, fileEncoding = "UTF-8")
writeLines(capture.output(sessionInfo()), paste0(output_path, ".sessionInfo.txt"))
cat("PASS: 6 x 250 R stats::loess grid rows\n")
