# Indicator-level signed TreeSHAP from the newly fitted local indicator model.
# Reference SHAP outputs are used only for post-fit QA.
# They are never used to construct current SHAP values, rankings,
# dependence data, or figure source data.
#
# Model and predictor inputs
# ----------------------
# Final indicator model:
#   10_indicator_no_coordinate_final.xgb
#
# Code-generated full-data predictor order:
#   03_selected_predictors.csv
#
# Formal full-data medians:
#   09_indicator_no_coordinate_full_medians.csv
#
# Formal 64-indicator current model table:
#   04_indicator_model_input_64_with_frozen_folds.csv
#
# OUTPUTS
# -------
# - signed TreeSHAP wide table
# - signed TreeSHAP long table
# - global mean-|SHAP| ranking
# - signed SHAP summary
# - top-10 indicator summary
# - full dependence source data
# - Fig. 6 source data: current top 6
# - Fig. 7 source data: current top 6 dependence predictors
# - domain-level SHAP summary
# - TreeSHAP additivity QA
# - comparison against the archived release
#
# IMPORTANT
# ---------
# This script does NOT retrain XGBoost.
# This script does NOT use historical SHAP values in current calculation.
# This script does NOT use coordinates or spatial indicator lags.
#
# 2026-09-17
# ======================================================================


# ======================================================================
# 0. SESSION / PACKAGES
# ======================================================================

options(
  stringsAsFactors = FALSE,
  scipen = 999
)

required_packages <- c(
  "readr",
  "dplyr",
  "tibble",
  "xgboost"
)

missing_packages <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    quietly = TRUE,
    FUN.VALUE = logical(1)
  )
]

if (length(missing_packages) > 0L) {
  stop(
    "Missing required packages: ",
    paste(missing_packages, collapse = ", ")
  )
}

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tibble)
  library(xgboost)
})


# ======================================================================
# 1. PATHS
# ======================================================================

source(file.path(Sys.getenv("EEQI_ROOT"), "code", "paths.R"), encoding = "UTF-8")
if (as.character(packageVersion("xgboost")) != "1.7.11.1") stop("R xgboost 1.7.11.1 required")
data_root <- work

a5c1_dir <- file.path(
  data_root,
  "07_MODEL_RESULTS",
  "indicator_model_no_coordinate"
)

model_file <- file.path(
  a5c1_dir,
  "10_indicator_no_coordinate_final.xgb"
)

feature_file <- file.path(
  a5c1_dir,
  "03_selected_predictors.csv"
)

median_file <- file.path(
  a5c1_dir,
  "09_indicator_no_coordinate_full_medians.csv"
)

model_input_file <- file.path(
  a5c1_dir,
  "04_indicator_model_input_64_with_frozen_folds.csv"
)

spatial_metadata_file <- file.path(root,"data/01_SOURCE_DATA/headwater_status.csv")
a5c1_metrics_file <- file.path(
  a5c1_dir,
  "06_indicator_no_coordinate_OOF_performance.csv"
)


# ----------------------------------------------------------------------
# Current A5C2 outputs
# ----------------------------------------------------------------------

shap_out_dir <- file.path(
  data_root,
  "08_SHAP",
  "indicator_model_no_coordinate"
)

qa_dir <- file.path(
  data_root,
  "13_QA_AUDIT",
  "indicator_SHAP"
)

dir.create(
  shap_out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  qa_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


# ----------------------------------------------------------------------
# Corrected release: historical SHAP tables are not inputs.

# 2. LOCKED CONTRACT
# ======================================================================

expected_n <- 187L
expected_p <- NA_integer_



shap_additivity_tolerance <- 1e-5


share_tolerance <- 1e-10


# ======================================================================
# 3. BASIC HELPERS
# ======================================================================

assert_file <- function(path, label) {

  if (!file.exists(path)) {
    stop(
      label,
      " not found:\n",
      path
    )
  }

  invisible(TRUE)
}


assert_unique_hydroid <- function(df, label) {

  if (!"HydroID" %in% names(df)) {
    stop(
      label,
      ": HydroID missing."
    )
  }

  if (
    nrow(df) != expected_n ||
    dplyr::n_distinct(df$HydroID) != expected_n ||
    anyDuplicated(df$HydroID)
  ) {
    stop(
      label,
      ": expected 187 rows / 187 unique HydroIDs; found ",
      nrow(df),
      " rows / ",
      dplyr::n_distinct(df$HydroID),
      " unique."
    )
  }

  invisible(TRUE)
}


first_existing_column <- function(
    df,
    candidates,
    required = TRUE,
    label = "column"
) {

  hit <- candidates[
    candidates %in% names(df)
  ]

  if (length(hit) >= 1L) {
    return(hit[[1]])
  }

  if (required) {
    stop(
      "Cannot detect ",
      label,
      ". Available columns: ",
      paste(
        names(df),
        collapse = ", "
      )
    )
  }

  NA_character_
}


is_coordinate <- function(x) {

  tolower(as.character(x)) %in% c(
    "lat",
    "lon",
    "latitude",
    "longitude"
  )
}


is_spatial_indicator <- function(x) {

  grepl(
    paste0(
      "_lag_q$|",
      "_lag_up$|",
      "_lag_u1$|",
      "_lag_dn$|",
      "neighbor|neighbour|",
      "upstream|downstream"
    ),
    as.character(x),
    ignore.case = TRUE
  )
}


# ======================================================================
# 4. DOMAIN MAPPING
#
# Selected indicator-level predictors are mapped to the four EEQI dimensions.
# ======================================================================

indicator_domain <- function(x) {

  result <- rep(
    NA_character_,
    length(x)
  )


  landscape_flag <- grepl(
    "^(ES_|LS_|PS_|landscape_)",
    x
  )

  result[landscape_flag] <-
    "Landscape configuration"


  ecological_indicators <- c(
    "WC",
    "Bio",
    "C_Sin",
    "C_Sto",
    "HQ",
    "SC",
    "WY"
  )

  result[
    x %in% ecological_indicators
  ] <- "Ecological functioning"


  environmental_indicators <- c(
    "TN",
    "TP",
    "As",
    "Cd",
    "Cr",
    "Cu",
    "Hg",
    "Ni",
    "Pb",
    "Zn",
    "SO2",
    "CO",
    "NO2",
    "O3", "PM2.5", "PM10"
  )

  result[
    x %in% environmental_indicators
  ] <- "Environmental quality"


  socioeconomic_indicators <- c(
    "GDP",
    "GDPD",
    "Pop",
    "Pop_den",
    "BLP",
    "TNL",
    "ANL",
    "HNLA",
    "TD"
  )

  result[
    x %in% socioeconomic_indicators
  ] <- "Socioeconomic activity"


  result
}


# ======================================================================
# 5. INPUT GATES
# ======================================================================

assert_file(
  model_file,
  "A5C1 final XGBoost model"
)

assert_file(
  feature_file,
  "A5C1 code-generated selected-predictor list"
)

assert_file(
  median_file,
  "A5C1 full-data medians"
)

assert_file(
  model_input_file,
  "A5C1 formal model input"
)

assert_file(
  spatial_metadata_file,
  "Existing spatial-context metadata"
)


# ======================================================================
# 6. READ CODE-GENERATED SELECTED-PREDICTOR ORDER
# ======================================================================

feature_tbl <- readr::read_csv(
  feature_file,
  show_col_types = FALSE
)

predictor_col <- first_existing_column(
  feature_tbl,
  c(
    "predictor",
    "feature",
    "variable",
    "indicator"
  ),
  label = "predictor column"
)

order_col <- first_existing_column(
  feature_tbl,
  c(
    "predictor_order",
    "feature_order",
    "candidate_order",
    "order",
    "rank"
  ),
  required = FALSE
)

if (!is.na(order_col)) {

  feature_tbl <- feature_tbl[
    order(
      as.numeric(
        feature_tbl[[order_col]]
      ),
      na.last = TRUE
    ),
    ,
    drop = FALSE
  ]
}

feature_order <- as.character(
  feature_tbl[[predictor_col]]
)

feature_order <- feature_order[
  !is.na(feature_order) &
  nzchar(feature_order)
]

expected_p <- length(feature_order)
expected_long_n <- expected_n * expected_p
if (expected_p < 1L || expected_p > 64L) {
  stop(
    "Invalid selected predictor count: ",
    length(feature_order),
    "."
  )
}

if (anyDuplicated(feature_order)) {
  stop(
    "Formal selected-predictor list contains duplicates."
  )
}

if (
  any(
    is_coordinate(
      feature_order
    )
  )
) {
  stop(
    "Coordinates detected in formal indicator predictors."
  )
}

if (
  any(
    is_spatial_indicator(
      feature_order
    )
  )
) {
  stop(
    "Spatial indicator lags detected in formal indicator predictors."
  )
}


# ======================================================================
# 7. DOMAIN QA
# ======================================================================

domain_order <- c(
  "Landscape configuration",
  "Ecological functioning",
  "Environmental quality",
  "Socioeconomic activity"
)

feature_domains <- indicator_domain(
  feature_order
)

if (anyNA(feature_domains)) {

  unmapped <- feature_order[
    is.na(feature_domains)
  ]

  stop(
    "Unmapped indicator domain(s): ",
    paste(
      unmapped,
      collapse = ", "
    )
  )
}

feature_domain_tbl <- tibble::tibble(
  predictor_order = seq_along(
    feature_order
  ),
  predictor = feature_order,
  domain = feature_domains
)

readr::write_csv(
  feature_domain_tbl,
  file.path(
    shap_out_dir,
    "01_predictor_domain_map.csv"
  )
)


# ======================================================================
# 8. READ FORMAL FULL-DATA MEDIANS
# ======================================================================

median_tbl <- readr::read_csv(
  median_file,
  show_col_types = FALSE
)

median_predictor_col <- first_existing_column(
  median_tbl,
  c(
    "predictor",
    "feature",
    "variable"
  ),
  label = "median predictor column"
)

median_value_col <- first_existing_column(
  median_tbl,
  c(
    "full_data_median",
    "median",
    "value"
  ),
  label = "median value column"
)

median_tbl <- median_tbl %>%
  dplyr::transmute(
    predictor = as.character(
      .data[[median_predictor_col]]
    ),
    full_data_median = as.numeric(
      .data[[median_value_col]]
    )
  )

if (
  !setequal(
    median_tbl$predictor,
    feature_order
  )
) {
  stop(
    "Full-data median predictor set does not match formal selected predictors."
  )
}

median_vector <- median_tbl$full_data_median[
  match(
    feature_order,
    median_tbl$predictor
  )
]

names(median_vector) <- feature_order

if (
  any(
    !is.finite(
      median_vector
    )
  )
) {
  stop(
    "One or more formal full-data medians are non-finite."
  )
}


# ======================================================================
# 9. READ FORMAL MODEL INPUT
# ======================================================================

model_input <- readr::read_csv(
  model_input_file,
  show_col_types = FALSE
)

assert_unique_hydroid(
  model_input,
  "A5C1 model input"
)

missing_predictors <- setdiff(
  feature_order,
  names(model_input)
)

if (length(missing_predictors) > 0L) {
  stop(
    "A5C1 model input is missing predictors: ",
    paste(
      missing_predictors,
      collapse = ", "
    )
  )
}


# ======================================================================
# 10. BUILD ORIGINAL AND IMPUTED 187 x selected feature count MATRICES
# ======================================================================

original_matrix <- as.matrix(
  model_input[
    ,
    feature_order,
    drop = FALSE
  ]
)

storage.mode(original_matrix) <- "double"

x_full <- original_matrix

for (j in seq_along(feature_order)) {

  feature <- feature_order[[j]]

  missing_index <- is.na(
    x_full[
      ,
      j
    ]
  )

  if (any(missing_index)) {

    x_full[
      missing_index,
      j
    ] <- median_vector[[feature]]
  }
}

storage.mode(x_full) <- "double"

colnames(x_full) <- feature_order

rownames(x_full) <- as.character(
  model_input$HydroID
)

if (
  any(
    !is.finite(
      x_full
    )
  )
) {
  stop(
    "Imputed full-data predictor matrix contains non-finite values."
  )
}

if (
  nrow(x_full) != expected_n ||
  ncol(x_full) != expected_p
) {
  stop(
    "Formal predictor matrix must be 187 x selected feature count."
  )
}


# ======================================================================
# 11. LOAD FORMAL A5C1 MODEL
# ======================================================================

final_model <- xgboost::xgb.load(
  model_file
)

d_full <- xgboost::xgb.DMatrix(
  data = x_full
)


# ======================================================================
# 12. FORMAL MODEL PREDICTIONS
# ======================================================================

model_prediction <- as.numeric(
  predict(
    final_model,
    d_full
  )
)

if (
  length(model_prediction) != expected_n ||
  any(
    !is.finite(
      model_prediction
    )
  )
) {
  stop(
    "Formal model prediction vector is invalid."
  )
}


# ======================================================================
# 13. EXACT TREESHAP FROM CURRENT FORMAL MODEL
#
# Native XGBoost TreeSHAP.
# ======================================================================

shap_raw <- predict(
  final_model,
  d_full,
  predcontrib = TRUE,
  approxcontrib = FALSE
)

shap_raw <- as.matrix(
  shap_raw
)

if (
  nrow(shap_raw) != expected_n
) {
  stop(
    "TreeSHAP row count is not 187."
  )
}

if (
  ncol(shap_raw) !=
  expected_p + 1L
) {
  stop(
    "TreeSHAP output must contain selected feature columns + BIAS; found ",
    ncol(shap_raw),
    " columns."
  )
}


# ======================================================================
# 14. NORMALIZE SHAP COLUMN NAMES
# ======================================================================

raw_names <- colnames(
  shap_raw
)

if (
  is.null(raw_names) ||
  length(raw_names) !=
  expected_p + 1L
) {

  colnames(shap_raw) <- c(
    feature_order,
    "BIAS"
  )

} else {

  bias_candidates <- which(
    toupper(raw_names) %in%
    c(
      "BIAS",
      "BASE_VALUE",
      "BASE"
    )
  )

  if (length(bias_candidates) == 1L) {

    bias_index <- bias_candidates[[1]]

    feature_indices <- setdiff(
      seq_len(
        ncol(shap_raw)
      ),
      bias_index
    )

    shap_raw <- shap_raw[
      ,
      c(
        feature_indices,
        bias_index
      ),
      drop = FALSE
    ]

    colnames(shap_raw)[
      ncol(shap_raw)
    ] <- "BIAS"
  }
}


# ======================================================================
# 15. EXTRACT SIGNED SHAP MATRIX
# ======================================================================

shap_matrix <- shap_raw[
  ,
  seq_len(expected_p),
  drop = FALSE
]

bias_value <- shap_raw[
  ,
  expected_p + 1L
]

if (
  is.null(
    colnames(
      shap_matrix
    )
  )
) {

  colnames(shap_matrix) <- feature_order
}


# ----------------------------------------------------------------------
# Feature-order gate
#
# If the binary model has no retained feature labels, the columns are
# already generated from x_full in formal feature order.
# ----------------------------------------------------------------------

if (
  !identical(
    colnames(shap_matrix),
    feature_order
  )
) {

  if (
    setequal(
      colnames(shap_matrix),
      feature_order
    )
  ) {

    shap_matrix <- shap_matrix[
      ,
      feature_order,
      drop = FALSE
    ]

  } else {

    stop(
      paste0(
        "TreeSHAP feature names do not match formal selected predictors.\n",
        "SHAP columns: ",
        paste(
          colnames(shap_matrix),
          collapse = ", "
        )
      )
    )
  }
}

storage.mode(shap_matrix) <- "double"


# ======================================================================
# 16. TREESHAP ADDITIVITY QA
# ======================================================================

shap_reconstructed_prediction <- rowSums(
  shap_matrix
) +
  bias_value

additivity_error <- abs(
  shap_reconstructed_prediction -
  model_prediction
)

additivity_max_abs_error <- max(
  additivity_error,
  na.rm = TRUE
)

additivity_mean_abs_error <- mean(
  additivity_error,
  na.rm = TRUE
)

additivity_pass <- (
  additivity_max_abs_error <=
  shap_additivity_tolerance
)


additivity_qa <- tibble::tibble(
  HydroID = model_input$HydroID,
  model_prediction = model_prediction,
  SHAP_reconstructed_prediction =
    shap_reconstructed_prediction,
  BIAS = bias_value,
  abs_error = additivity_error
)

readr::write_csv(
  additivity_qa,
  file.path(
    qa_dir,
    "01_TreeSHAP_additivity_byHydroID.csv"
  )
)

if (!additivity_pass) {
  stop(
    "TreeSHAP additivity failed. Max abs error = ",
    format(
      additivity_max_abs_error,
      scientific = TRUE,
      digits = 16
    )
  )
}


# ======================================================================
# 17. SHAP WIDE OUTPUT
# ======================================================================

shap_wide <- tibble::as_tibble(
  shap_matrix
)

names(shap_wide) <- paste0(
  "SHAP_",
  feature_order
)

shap_wide <- dplyr::bind_cols(
  tibble::tibble(
    HydroID = model_input$HydroID,
    model_prediction = model_prediction,
    BIAS = bias_value
  ),
  shap_wide
)

readr::write_csv(
  shap_wide,
  file.path(
    shap_out_dir,
    "02_no_coordinate_SHAP_wide.csv"
  )
)


# ======================================================================
# 18. SHAP LONG OUTPUT
#
# Matrix vectorization is column-major in R.
# ======================================================================

shap_long <- tibble::tibble(
  HydroID = rep(
    model_input$HydroID,
    times = expected_p
  ),
  predictor = rep(
    feature_order,
    each = expected_n
  ),
  original_value = as.vector(
    original_matrix
  ),
  model_value = as.vector(
    x_full
  ),
  SHAP_value = as.vector(
    shap_matrix
  )
) %>%
  dplyr::mutate(
    predictor_order = match(
      predictor,
      feature_order
    ),
    domain = indicator_domain(
      predictor
    ),
    was_imputed = is.na(
      original_value
    ),
    abs_SHAP = abs(
      SHAP_value
    ),
    eeq_dimension = stringr::str_to_lower(
      domain
    )
  ) %>%
  dplyr::arrange(
    predictor_order,
    HydroID
  )

spatial_metadata <- readr::read_csv(
  spatial_metadata_file,
  show_col_types = FALSE
) %>%
  dplyr::transmute(
    HydroID = as.character(HydroID),
    is_headwater = as.logical(is_headwater)
  )

assert_unique_hydroid(
  spatial_metadata,
  "Existing spatial-context metadata"
)

if (anyNA(spatial_metadata$is_headwater)) {
  stop("Existing spatial-context metadata contains missing is_headwater values.")
}

shap_long <- shap_long %>%
  dplyr::mutate(
    HydroID = as.character(HydroID),
    spatial_context = dplyr::case_when(
      grepl(
        "(^|_)lag_(U1|UP)$",
        predictor,
        ignore.case = TRUE
      ) ~ "upstream",
      grepl(
        "_lag_",
        predictor,
        ignore.case = TRUE
      ) ~ "unknown",
      TRUE ~ "local"
    )
  ) %>%
  dplyr::left_join(
    spatial_metadata,
    by = "HydroID",
    relationship = "many-to-one"
  )

if (
  nrow(shap_long) !=
  expected_long_n
) {
  stop(
    "SHAP long table should contain ",
    expected_long_n,
    " rows; found ",
    nrow(shap_long),
    "."
  )
}

if (
  anyNA(
    shap_long$SHAP_value
  )
) {
  stop(
    "SHAP long table contains missing SHAP values."
  )
}

if (!"eeq_dimension" %in% colnames(shap_long)) {
  stop("Missing eeq_dimension before SHAP export")
}

if (
  anyNA(shap_long$eeq_dimension) ||
  any(!nzchar(shap_long$eeq_dimension)) ||
  !setequal(
    unique(shap_long$eeq_dimension),
    stringr::str_to_lower(domain_order)
  )
) {
  stop("Invalid eeq_dimension mapping before SHAP export")
}

cat("EEQ_DIMENSION_MAPPING_PASS\n")

SHAP_long <- shap_long

print(names(SHAP_long))
print(sum(is.na(SHAP_long$is_headwater)))
print(sum(is.na(SHAP_long$spatial_context)))
print(sum(is.na(SHAP_long$eeq_dimension)))

if (
  anyNA(SHAP_long$is_headwater) ||
  anyNA(SHAP_long$spatial_context) ||
  anyNA(SHAP_long$eeq_dimension)
) {
  stop("Spatial-context metadata or EEQ dimension mapping contains missing values.")
}

readr::write_csv(
  SHAP_long,
  file.path(
    shap_out_dir,
    "03_no_coordinate_SHAP_long.csv"
  )
)


# ======================================================================
# 19. GLOBAL SHAP RANKING
# ======================================================================

global_ranking <- shap_long %>%
  dplyr::group_by(
    predictor,
    predictor_order,
    domain
  ) %>%
  dplyr::summarise(
    n = dplyr::n(),
    mean_abs_SHAP = mean(
      abs_SHAP
    ),
    mean_SHAP = mean(
      SHAP_value
    ),
    median_SHAP = stats::median(
      SHAP_value
    ),
    sd_SHAP = stats::sd(
      SHAP_value
    ),
    min_SHAP = min(
      SHAP_value
    ),
    max_SHAP = max(
      SHAP_value
    ),
    positive_fraction = mean(
      SHAP_value > 0
    ),
    negative_fraction = mean(
      SHAP_value < 0
    ),
    zero_fraction = mean(
      SHAP_value == 0
    ),
    .groups = "drop"
  ) %>%
  dplyr::arrange(
    dplyr::desc(
      mean_abs_SHAP
    ),
    predictor_order
  ) %>%
  dplyr::mutate(
    rank = dplyr::row_number(),
    global_share = mean_abs_SHAP /
      sum(
        mean_abs_SHAP
      ),
    global_share_percent =
      100 * global_share
  ) %>%
  dplyr::select(
    rank,
    predictor,
    predictor_order,
    domain,
    n,
    mean_abs_SHAP,
    global_share,
    global_share_percent,
    mean_SHAP,
    median_SHAP,
    sd_SHAP,
    min_SHAP,
    max_SHAP,
    positive_fraction,
    negative_fraction,
    zero_fraction
  )


global_share_sum <- sum(
  global_ranking$global_share
)

share_pass <- abs(
  global_share_sum - 1
) <= share_tolerance

if (!share_pass) {
  stop(
    "Global SHAP shares do not sum to 1."
  )
}


readr::write_csv(
  global_ranking,
  file.path(
    shap_out_dir,
    "04_no_coordinate_SHAP_global_ranking.csv"
  )
)


# ======================================================================
# 20. SIGNED SHAP SUMMARY
# ======================================================================

signed_summary <- shap_long %>%
  dplyr::group_by(
    predictor,
    predictor_order,
    domain
  ) %>%
  dplyr::summarise(
    n = dplyr::n(),
    mean_SHAP = mean(
      SHAP_value
    ),
    median_SHAP = stats::median(
      SHAP_value
    ),
    mean_abs_SHAP = mean(
      abs_SHAP
    ),
    positive_SHAP_sum = sum(
      pmax(
        SHAP_value,
        0
      )
    ),
    negative_SHAP_sum = sum(
      pmin(
        SHAP_value,
        0
      )
    ),
    positive_fraction = mean(
      SHAP_value > 0
    ),
    negative_fraction = mean(
      SHAP_value < 0
    ),
    .groups = "drop"
  ) %>%
  dplyr::left_join(
    global_ranking %>%
      dplyr::select(
        predictor,
        rank,
        global_share,
        global_share_percent
      ),
    by = "predictor"
  ) %>%
  dplyr::arrange(
    rank
  )

readr::write_csv(
  signed_summary,
  file.path(
    shap_out_dir,
    "05_no_coordinate_signed_SHAP_summary.csv"
  )
)


# ======================================================================
# 21. TOP-10 SUMMARY
# ======================================================================

top10_summary <- global_ranking %>%
  dplyr::slice_head(
    n = 10
  )

readr::write_csv(
  top10_summary,
  file.path(
    shap_out_dir,
    "06_top10_indicator_summary.csv"
  )
)


# ======================================================================
# 22. DOMAIN-LEVEL SHAP SUMMARY
# ======================================================================

domain_summary <- shap_long %>%
  dplyr::group_by(
    domain
  ) %>%
  dplyr::summarise(
    predictor_count = dplyr::n_distinct(
      predictor
    ),
    total_mean_abs_SHAP = sum(
      tapply(
        abs_SHAP,
        predictor,
        mean
      )
    ),
    mean_signed_SHAP = mean(
      SHAP_value
    ),
    positive_fraction = mean(
      SHAP_value > 0
    ),
    negative_fraction = mean(
      SHAP_value < 0
    ),
    .groups = "drop"
  ) %>%
  dplyr::mutate(
    domain = factor(
      domain,
      levels = domain_order
    )
  ) %>%
  dplyr::arrange(
    domain
  ) %>%
  dplyr::mutate(
    domain = as.character(
      domain
    ),
    global_share =
      total_mean_abs_SHAP /
      sum(
        total_mean_abs_SHAP
      ),
    global_share_percent =
      100 * global_share
  )

readr::write_csv(
  domain_summary,
  file.path(
    shap_out_dir,
    "07_indicator_domain_SHAP_summary.csv"
  )
)


# ======================================================================
# 23. FULL DEPENDENCE SOURCE DATA
#
# model_value = exact value supplied to XGBoost after formal median
# imputation. original_value is retained separately.
# ======================================================================

dependence_source <- shap_long %>%
  dplyr::left_join(
    global_ranking %>%
      dplyr::select(
        predictor,
        rank,
        global_share_percent
      ),
    by = "predictor"
  ) %>%
  dplyr::select(
    HydroID,
    predictor,
    predictor_order,
    rank,
    domain,
    original_value,
    model_value,
    was_imputed,
    SHAP_value,
    abs_SHAP,
    global_share_percent
  ) %>%
  dplyr::arrange(
    rank,
    HydroID
  )

readr::write_csv(
  dependence_source,
  file.path(
    shap_out_dir,
    "10_no_coordinate_dependence_source.csv"
  )
)


# ======================================================================
# 24–25. Validate the six indicators used in the final figures.
# Final plotting files are prepared by figures/code from the authoritative
# global ranking and dependence table written above.
# ======================================================================
top6_predictors <- global_ranking %>% dplyr::slice_head(n = 6) %>% dplyr::pull(predictor)
fig6_top6 <- global_ranking %>% dplyr::filter(predictor %in% top6_predictors) %>% dplyr::arrange(rank)
fig7_dependence <- dependence_source %>% dplyr::filter(predictor %in% top6_predictors)

# ======================================================================
# 26. MODEL / SHAP CORE QA
# ======================================================================

core_qa <- tibble::tibble(
  check = c(
    "N_187",
    "PREDICTOR_COUNT",
    "NO_COORDINATES",
    "NO_SPATIAL_INDICATOR_LAGS",
    "FULL_MEDIANS_MATCH",
    "MODEL_PREDICTIONS_FINITE",
    "SHAP_ROWS_187",
    "SHAP_FEATURE_COLUMNS",
    "SHAP_FEATURE_ORDER",
    "SHAP_LONG_ROWS",
    "SHAP_LONG_NO_MISSING",
    "TREESHAP_ADDITIVITY",
    "GLOBAL_SHARE_SUM_1",
    "FIG6_TOP6_COUNT",
    "FIG7_TOP6_COUNT"
  ),
  status = c(
    ifelse(
      nrow(model_input) == expected_n,
      "PASS",
      "FAIL"
    ),
    ifelse(
      length(feature_order) == expected_p,
      "PASS",
      "FAIL"
    ),
    ifelse(
      !any(
        is_coordinate(
          feature_order
        )
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      !any(
        is_spatial_indicator(
          feature_order
        )
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      identical(
        names(median_vector),
        feature_order
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      all(
        is.finite(
          model_prediction
        )
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      nrow(shap_matrix) == expected_n,
      "PASS",
      "FAIL"
    ),
    ifelse(
      ncol(shap_matrix) == expected_p,
      "PASS",
      "FAIL"
    ),
    ifelse(
      identical(
        colnames(shap_matrix),
        feature_order
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      nrow(shap_long) ==
      expected_long_n,
      "PASS",
      "FAIL"
    ),
    ifelse(
      !anyNA(
        shap_long$SHAP_value
      ),
      "PASS",
      "FAIL"
    ),
    ifelse(
      additivity_pass,
      "PASS",
      "FAIL"
    ),
    ifelse(
      share_pass,
      "PASS",
      "FAIL"
    ),
    ifelse(
      length(
        unique(
          fig6_top6$predictor
        )
      ) == 6L,
      "PASS",
      "FAIL"
    ),
    ifelse(
      length(
        unique(
          fig7_dependence$predictor
        )
      ) == 6L,
      "PASS",
      "FAIL"
    )
  )
)

readr::write_csv(
  core_qa,
  file.path(
    qa_dir,
    "02_indicator_SHAP_core_QA.csv"
  )
)

core_pass <- all(
  core_qa$status == "PASS"
)



stopifnot(core_pass)
cat("Indicator SHAP PASS; features =",expected_p,"; rows =",nrow(shap_long),"\n")
