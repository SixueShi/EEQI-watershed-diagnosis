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
out_dir <- file.path(work,"07_MODEL_RESULTS/indicator_model_no_coordinate")
dir.create(out_dir, recursive=TRUE, showWarnings=FALSE)
candidate_order_file <- file.path(processed,"indicator_model/01_local_candidate_64.csv")
candidate_value_file <- file.path(work,"06_MODEL_INPUTS/indicator_model/candidate_64_current.csv")
current_eeqi_file <- file.path(work,"04_EEQI_FINAL/EEQI_min_max_byHydroID.csv")
fold_file <- file.path(auth,"indicator_model/EEQI20260426/Spatial_block_fold_assignment.csv")
response_field <- "EEQI_min_max"
expected_n <- 187L
expected_candidate_n <- 64L
correlation_threshold <- 0.90
expected_fold_counts <- c(36L,37L,40L,37L,37L)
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


assert_187_unique <- function(df, label) {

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
      " unique HydroIDs."
    )
  }

  invisible(TRUE)
}


strict_numeric <- function(x, label) {

  result <- suppressWarnings(
    as.numeric(x)
  )

  bad <- is.na(result) & !is.na(x)

  if (any(bad)) {
    stop(
      "Non-numeric values detected in ",
      label
    )
  }

  result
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


pick_column <- function(df, candidates, label) {

  hit <- candidates[
    candidates %in% names(df)
  ]

  if (length(hit) != 1L) {
    stop(
      "Cannot uniquely detect ",
      label,
      ". Candidates found: ",
      paste(hit, collapse = ", "),
      "\nAvailable columns: ",
      paste(names(df), collapse = ", ")
    )
  }

  hit[[1]]
}


read_predictor_list <- function(
    path,
    expected_count,
    label
) {

  x <- readr::read_csv(
    path,
    show_col_types = FALSE
  )

  predictor_col <- pick_column(
    x,
    c(
      "predictor",
      "feature",
      "variable",
      "indicator"
    ),
    paste0(label, " predictor column")
  )

  order_candidates <- c(
    "candidate_order",
    "predictor_order",
    "feature_order",
    "order",
    "rank"
  )

  order_cols <- order_candidates[
    order_candidates %in% names(x)
  ]

  if (length(order_cols) > 0L) {

    order_col <- order_cols[[1]]

    x <- x[
      order(
        suppressWarnings(
          as.numeric(x[[order_col]])
        ),
        na.last = TRUE
      ),
      ,
      drop = FALSE
    ]
  }

  result <- as.character(
    x[[predictor_col]]
  )

  result <- result[
    !is.na(result) &
    nzchar(result)
  ]

  if (length(result) != expected_count) {
    stop(
      label,
      ": expected ",
      expected_count,
      " predictors, found ",
      length(result),
      "."
    )
  }

  if (anyDuplicated(result)) {
    stop(
      label,
      ": duplicated predictors detected."
    )
  }

  result
}


# ======================================================================
# 4. MEDIAN IMPUTATION
# ======================================================================

fit_medians <- function(data, fields) {

  setNames(
    vapply(
      fields,
      function(field) {

        stats::median(
          data[[field]],
          na.rm = TRUE
        )
      },
      numeric(1)
    ),
    fields
  )
}


apply_medians <- function(data, medians) {

  output <- data

  for (field in names(medians)) {

    if (is.finite(medians[[field]])) {

      output[[field]][
        is.na(output[[field]])
      ] <- medians[[field]]
    }
  }

  output
}


# ======================================================================
# 5. FORMAL GREEDY CORRELATION FILTER
# ======================================================================

greedy_correlation_filter <- function(
    data,
    fields,
    threshold = 0.90
) {

  retained <- unique(
    fields[
      fields %in% names(data)
    ]
  )

  original_order <- retained

  log_rows <- list()

  iteration <- 0L


  # --------------------------------------------------------------------
  # Constant-variance variables
  # --------------------------------------------------------------------

  variances <- vapply(
    retained,
    function(field) {

      stats::var(
        data[[field]],
        na.rm = TRUE
      )
    },
    numeric(1)
  )

  constants <- names(variances)[
    !is.finite(variances) |
    variances == 0
  ]

  if (length(constants) > 0L) {

    for (field in constants) {

      iteration <- iteration + 1L

      log_rows[[length(log_rows) + 1L]] <- data.frame(
        iteration = iteration,
        predictor_a = field,
        predictor_b = NA_character_,
        abs_correlation = NA_real_,
        variance_a = variances[[field]],
        variance_b = NA_real_,
        dropped_predictor = field,
        reason = "constant_variance",
        stringsAsFactors = FALSE
      )
    }

    retained <- setdiff(
      retained,
      constants
    )
  }


  # --------------------------------------------------------------------
  # Greedy |r| filter
  # --------------------------------------------------------------------

  while (length(retained) > 2L) {

    correlation_matrix <- suppressWarnings(
      stats::cor(
        data[
          ,
          retained,
          drop = FALSE
        ],
        use = "pairwise.complete.obs"
      )
    )

    diag(correlation_matrix) <- 0

    absolute_matrix <- abs(
      correlation_matrix
    )

    maximum <- suppressWarnings(
      max(
        absolute_matrix,
        na.rm = TRUE
      )
    )

    if (
      !is.finite(maximum) ||
      maximum <= threshold
    ) {
      break
    }

    pair <- which(
      absolute_matrix == maximum,
      arr.ind = TRUE
    )[1, ]

    predictor_a <- rownames(
      absolute_matrix
    )[pair[[1]]]

    predictor_b <- colnames(
      absolute_matrix
    )[pair[[2]]]

    variance_a <- stats::var(
      data[[predictor_a]],
      na.rm = TRUE
    )

    variance_b <- stats::var(
      data[[predictor_b]],
      na.rm = TRUE
    )

    dropped_predictor <- if (
      variance_a < variance_b
    ) {
      predictor_a
    } else {
      predictor_b
    }

    iteration <- iteration + 1L

    log_rows[[length(log_rows) + 1L]] <- data.frame(
      iteration = iteration,
      predictor_a = predictor_a,
      predictor_b = predictor_b,
      abs_correlation = maximum,
      variance_a = variance_a,
      variance_b = variance_b,
      dropped_predictor = dropped_predictor,
      reason = "greedy_lower_variance",
      stringsAsFactors = FALSE
    )

    retained <- retained[
      retained != dropped_predictor
    ]
  }


  list(
    retained = original_order[
      original_order %in% retained
    ],
    log = if (length(log_rows) > 0L) {
      dplyr::bind_rows(log_rows)
    } else {
      data.frame()
    }
  )
}


# ======================================================================
# 6. METRICS
# ======================================================================

calculate_metrics <- function(
    observed,
    predicted
) {

  valid <- is.finite(observed) &
    is.finite(predicted)

  observed <- observed[valid]
  predicted <- predicted[valid]

  residual <- observed - predicted

  sse <- sum(
    residual^2
  )

  sst <- sum(
    (
      observed -
      mean(observed)
    )^2
  )

  tibble::tibble(
    n = length(observed),
    R2 = 1 - sse / sst,
    RMSE = sqrt(
      mean(
        residual^2
      )
    ),
    MAE = mean(
      abs(
        residual
      )
    ),
    Pearson_r = stats::cor(
      observed,
      predicted,
      method = "pearson"
    ),
    Spearman_rho = stats::cor(
      observed,
      predicted,
      method = "spearman"
    )
  )
}


# ======================================================================
# 7. FORMAL FROZEN-FOLD XGBOOST
#
# Recovered exact OOF protocol:
# D_foldwise_refilter_fold_plus_partition_sizes
# ======================================================================

fit_formal_frozen_cv <- function(
    data,
    response_field,
    candidate_order,
    final_feature_order,
    fold_id,
    parameters,
    correlation_filter = TRUE,
    correlation_threshold = 0.90,
    validation_seed_rule = "fold_plus_partition_sizes"
) {

  if (
    length(fold_id) != nrow(data) ||
    anyNA(fold_id)
  ) {
    stop(
      "Frozen fold vector is invalid."
    )
  }


  # --------------------------------------------------------------------
  # Feature gates
  # --------------------------------------------------------------------

  all_model_features <- unique(
    c(
      candidate_order,
      final_feature_order
    )
  )

  if (
    any(
      is_coordinate(
        all_model_features
      )
    )
  ) {
    stop(
      "Coordinates found in formal model features."
    )
  }

  if (
    any(
      is_spatial_indicator(
        all_model_features
      )
    )
  ) {
    stop(
      "Spatial indicator lags found in formal model features."
    )
  }

  missing_candidates <- setdiff(
    candidate_order,
    names(data)
  )

  if (length(missing_candidates) > 0L) {
    stop(
      "Model data missing candidate predictors: ",
      paste(
        missing_candidates,
        collapse = ", "
      )
    )
  }

  missing_final_features <- setdiff(
    final_feature_order,
    names(data)
  )

  if (length(missing_final_features) > 0L) {
    stop(
      "Model data missing final predictors: ",
      paste(
        missing_final_features,
        collapse = ", "
      )
    )
  }


  folds <- sort(
    unique(
      fold_id
    )
  )

  if (
    !identical(
      as.integer(folds),
      1:5
    )
  ) {
    stop(
      "Formal folds must be exactly 1:5."
    )
  }


  oof_prediction <- rep(
    NA_real_,
    nrow(data)
  )

  best_iterations <- integer(
    length(folds)
  )

  fold_artifacts <- vector(
    "list",
    length(folds)
  )


  # ====================================================================
  # OUTER SPATIAL CV
  # ====================================================================

  for (j in seq_along(folds)) {

    fold <- folds[[j]]

    message(
      "Running frozen fold ",
      fold,
      " / 5 ..."
    )

    test_index <- which(
      fold_id == fold
    )

    train_index <- which(
      fold_id != fold
    )

    train_data <- data[
      train_index,
      ,
      drop = FALSE
    ]

    test_data <- data[
      test_index,
      ,
      drop = FALSE
    ]


    # ------------------------------------------------------------------
    # TRAINING-FOLD-ONLY MEDIAN IMPUTATION
    #
    # IMPORTANT:
    # Start from all formal 64 candidate predictors.
    # ------------------------------------------------------------------

    medians <- fit_medians(
      train_data,
      candidate_order
    )

    train_data <- apply_medians(
      train_data,
      medians
    )

    test_data <- apply_medians(
      test_data,
      medians
    )


    # ------------------------------------------------------------------
    # OUTER-FOLD CORRELATION FILTER
    #
    # IMPORTANT:
    # The filter is re-fitted using outer training data only.
    # ------------------------------------------------------------------

    if (correlation_filter) {

      fold_filter <- greedy_correlation_filter(
        data = train_data,
        fields = candidate_order,
        threshold = correlation_threshold
      )

      fold_features <- fold_filter$retained
      fold_filter_log <- fold_filter$log

    } else {

      fold_features <- final_feature_order
      fold_filter_log <- data.frame()
    }


    if (length(fold_features) < 1L) {
      stop(
        "No predictors retained in fold ",
        fold,
        "."
      )
    }


    # ------------------------------------------------------------------
    # MATRICES
    # ------------------------------------------------------------------

    x_train <- as.matrix(
      train_data[
        ,
        fold_features,
        drop = FALSE
      ]
    )

    x_test <- as.matrix(
      test_data[
        ,
        fold_features,
        drop = FALSE
      ]
    )

    storage.mode(x_train) <- "double"
    storage.mode(x_test) <- "double"

    y_train <- as.numeric(
      train_data[[response_field]]
    )

    y_test <- as.numeric(
      test_data[[response_field]]
    )


    # ------------------------------------------------------------------
    # RECOVERED INNER VALIDATION SEED
    #
    # Exact A5C1 protocol recovered by 06B:
    #
    # seed =
    #   1000 +
    #   outer fold +
    #   n outer-training +
    #   n outer-test
    # ------------------------------------------------------------------

    if (
      identical(
        validation_seed_rule,
        "fold_plus_partition_sizes"
      )
    ) {

      validation_seed <- 1000L +
        as.integer(fold) +
        length(train_index) +
        length(test_index)

    } else if (
      identical(
        validation_seed_rule,
        "fold_only"
      )
    ) {

      validation_seed <- 1000L +
        as.integer(fold)

    } else {

      stop(
        "Unknown validation_seed_rule: ",
        validation_seed_rule
      )
    }


    set.seed(
      validation_seed
    )


    validation_n <- max(
      1L,
      floor(
        parameters$validation_fraction *
        nrow(x_train)
      )
    )

    validation_index <- sample(
      seq_len(
        nrow(x_train)
      ),
      size = validation_n,
      replace = FALSE
    )

    fitting_index <- setdiff(
      seq_len(
        nrow(x_train)
      ),
      validation_index
    )


    # ------------------------------------------------------------------
    # DMATRIX
    # ------------------------------------------------------------------

    dtrain <- xgboost::xgb.DMatrix(
      data = x_train[
        fitting_index,
        ,
        drop = FALSE
      ],
      label = y_train[
        fitting_index
      ]
    )

    dvalidation <- xgboost::xgb.DMatrix(
      data = x_train[
        validation_index,
        ,
        drop = FALSE
      ],
      label = y_train[
        validation_index
      ]
    )

    dtest <- xgboost::xgb.DMatrix(
      data = x_test,
      label = y_test
    )


    # ------------------------------------------------------------------
    # XGBOOST
    # ------------------------------------------------------------------

    model <- xgboost::xgb.train(
      params = list(
        booster = parameters$booster,
        objective = parameters$objective,
        eta = parameters$eta,
        max_depth = parameters$max_depth,
        subsample = parameters$subsample,
        colsample_bytree = parameters$colsample_bytree,
        min_child_weight = parameters$min_child_weight
      ),
      data = dtrain,
      nrounds = parameters$nrounds_max,
      watchlist = list(
        train = dtrain,
        validation = dvalidation
      ),
      early_stopping_rounds = parameters$early_stopping_rounds,
      verbose = 0
    )


    # ------------------------------------------------------------------
    # HELD-OUT PREDICTION
    # ------------------------------------------------------------------

    oof_prediction[test_index] <- as.numeric(
      stats::predict(
        model,
        dtest
      )
    )

    best_iterations[[j]] <- as.integer(
      model$best_iteration
    )


    # ------------------------------------------------------------------
    # FOLD AUDIT
    # ------------------------------------------------------------------

    fold_artifacts[[j]] <- list(
      fold = fold,
      validation_seed = validation_seed,
      best_iteration = best_iterations[[j]],
      retained_features = fold_features,
      retained_feature_count = length(fold_features),
      training_medians = medians,
      filter_log = fold_filter_log,
      n_train_outer = length(train_index),
      n_test_outer = length(test_index),
      n_validation_inner = validation_n
    )
  }


  if (anyNA(oof_prediction)) {
    stop(
      "OOF predictions contain NA."
    )
  }


  # ====================================================================
  # FINAL NROUNDS
  # ====================================================================

  final_nrounds <- max(
    50L,
    as.integer(
      round(
        mean(
          best_iterations
        )
      )
    )
  )


  # ====================================================================
  # FULL-DATA FINAL MODEL
  #
  # Uses the independently code-generated full-data selected predictors.
  # ====================================================================

  full_medians <- fit_medians(
    data,
    final_feature_order
  )

  full_data <- apply_medians(
    data,
    full_medians
  )

  x_full <- as.matrix(
    full_data[
      ,
      final_feature_order,
      drop = FALSE
    ]
  )

  storage.mode(x_full) <- "double"

  d_full <- xgboost::xgb.DMatrix(
    data = x_full,
    label = as.numeric(
      full_data[[response_field]]
    )
  )


  # --------------------------------------------------------------------
  # Formal final full-data model seed
  #
  # This does not affect the already recovered OOF protocol.
  # Locked-model prediction parity is reported separately below.
  # --------------------------------------------------------------------

  set.seed(123L)

  final_model <- xgboost::xgb.train(
    params = list(
      booster = parameters$booster,
      objective = parameters$objective,
      eta = parameters$eta,
      max_depth = parameters$max_depth,
      subsample = parameters$subsample,
      colsample_bytree = parameters$colsample_bytree,
      min_child_weight = parameters$min_child_weight
    ),
    data = d_full,
    nrounds = final_nrounds,
    verbose = 0
  )


  list(
    oof_prediction = oof_prediction,
    best_iterations = best_iterations,
    fold_artifacts = fold_artifacts,
    final_nrounds = final_nrounds,
    final_medians = full_medians,
    full_data_imputed = full_data,
    final_model = final_model
  )
}

candidate64 <- read_predictor_list(candidate_order_file,expected_count=expected_candidate_n,label="64 ordered candidates")
candidate_values <- readr::read_csv(
  candidate_value_file,
  show_col_types = FALSE
)

if (!"HydroID" %in% names(candidate_values)) {
  stop(
    "Formal candidate-value table has no HydroID."
  )
}

candidate_values$HydroID <- as.integer(
  candidate_values$HydroID
)

assert_187_unique(
  candidate_values,
  "Formal candidate-value table"
)

missing_candidate_columns <- setdiff(
  candidate64,
  names(candidate_values)
)

if (length(missing_candidate_columns) > 0L) {
  stop(
    "Candidate-value table missing predictors: ",
    paste(
      missing_candidate_columns,
      collapse = ", "
    )
  )
}

for (feature in candidate64) {

  candidate_values[[feature]] <- strict_numeric(
    candidate_values[[feature]],
    feature
  )
}


# ======================================================================
# 11. READ CURRENT STAGE-2 EEQI
# ======================================================================

eeqi_current <- readr::read_csv(
  current_eeqi_file,
  show_col_types = FALSE
)

if (
  !all(
    c(
      "HydroID",
      response_field
    ) %in% names(eeqi_current)
  )
) {
  stop(
    "Current EEQI file must contain HydroID and ",
    response_field,
    "."
  )
}

eeqi_current <- eeqi_current %>%
  dplyr::transmute(
    HydroID = as.integer(HydroID),
    EEQI_min_max = as.numeric(
      .data[[response_field]]
    )
  )

assert_187_unique(
  eeqi_current,
  "Current Stage-2 EEQI"
)

if (
  anyNA(
    eeqi_current[[response_field]]
  )
) {
  stop(
    "Current Stage-2 EEQI contains NA."
  )
}


full_filter <- greedy_correlation_filter(candidate_values,candidate64,correlation_threshold)
retained <- full_filter$retained
stopifnot(length(retained)>0L)

if (
  any(
    is_coordinate(
      retained
    )
  )
) {
  stop(
    "Coordinate detected in code-generated retained predictors."
  )
}

if (
  any(
    is_spatial_indicator(
      retained
    )
  )
) {
  stop(
    "Spatial indicator detected in code-generated retained predictors."
  )
}

fold_raw <- readr::read_csv(
  fold_file,
  show_col_types = FALSE
)

if (!"HydroID" %in% names(fold_raw)) {
  stop(
    "Frozen fold file has no HydroID."
  )
}

fold_raw$HydroID <- as.integer(
  fold_raw$HydroID
)

if (
  "block_size_m" %in%
  names(fold_raw)
) {
  fold_raw <- fold_raw %>%
    dplyr::filter(
      as.numeric(block_size_m) == 30000
    )
}

if (
  "block_size" %in%
  names(fold_raw)
) {

  available_block_sizes <- unique(
    suppressWarnings(
      as.numeric(
        fold_raw$block_size
      )
    )
  )

  available_block_sizes <- available_block_sizes[
    is.finite(
      available_block_sizes
    )
  ]

  if (
    30000 %in%
    available_block_sizes
  ) {
    fold_raw <- fold_raw %>%
      dplyr::filter(
        as.numeric(block_size) == 30000
      )
  }
}

if (
  "seed" %in%
  names(fold_raw)
) {
  fold_raw <- fold_raw %>%
    dplyr::filter(
      as.integer(seed) == 123L
    )
}

if (
  "block_seed" %in%
  names(fold_raw)
) {
  fold_raw <- fold_raw %>%
    dplyr::filter(
      as.integer(block_seed) == 123L
    )
}

if (
  "repeat_id" %in%
  names(fold_raw)
) {
  fold_raw <- fold_raw %>%
    dplyr::filter(
      as.integer(repeat_id) == 0L
    )
}

fold_col <- pick_column(
  fold_raw,
  c(
    "fold_id",
    "fold",
    "Fold",
    "foldID",
    "folds"
  ),
  "frozen fold column"
)

fold_tbl <- fold_raw %>%
  dplyr::transmute(
    HydroID = as.integer(HydroID),
    fold_id = as.integer(
      .data[[fold_col]]
    )
  )

assert_187_unique(
  fold_tbl,
  "Frozen formal fold table"
)

observed_fold_counts <- as.integer(
  table(
    factor(
      fold_tbl$fold_id,
      levels = 1:5
    )
  )
)

fold_counts_pass <- identical(
  unname(
    observed_fold_counts
  ),
  unname(
    expected_fold_counts
  )
)

if (!fold_counts_pass) {
  stop(
    paste0(
      "Frozen fold counts differ.\n",
      "Observed = ",
      paste(
        observed_fold_counts,
        collapse = " / "
      ),
      "\nExpected = ",
      paste(
        expected_fold_counts,
        collapse = " / "
      )
    )
  )
}


# ======================================================================
# 18. BUILD FORMAL MODEL TABLE
#
# IMPORTANT:
# Keep all 64 predictors here because every outer fold must re-run the
# formal correlation filter from the complete candidate pool.
# ======================================================================

model_data <- candidate_values %>%
  dplyr::select(
    HydroID,
    dplyr::all_of(
      candidate64
    )
  ) %>%
  dplyr::left_join(
    eeqi_current,
    by = "HydroID",
    relationship = "one-to-one"
  ) %>%
  dplyr::left_join(
    fold_tbl,
    by = "HydroID",
    relationship = "one-to-one"
  )

assert_187_unique(
  model_data,
  "Formal model table"
)

if (
  anyNA(
    model_data[[response_field]]
  )
) {
  stop(
    "Formal model table contains missing EEQI."
  )
}

if (
  anyNA(
    model_data$fold_id
  )
) {
  stop(
    "Formal model table contains missing fold IDs."
  )
}


# ======================================================================
# 19. FORMAL XGBOOST SETTINGS
# ======================================================================

parameters <- list(
  booster = "gbtree",
  objective = "reg:squarederror",
  eta = 0.05,
  max_depth = 6L,
  subsample = 0.8,
  colsample_bytree = 0.8,
  min_child_weight = 1,
  nrounds_max = 5000L,
  early_stopping_rounds = 50L,
  validation_fraction = 0.20
)

# The immutable candidate order is stored once in data/02_PROCESSED_INDICATORS.

readr::write_csv(
  full_filter$log,
  file.path(
    out_dir,
    "02_no_coordinate_correlation_filter.csv"
  ),
  na = ""
)

readr::write_csv(
  tibble::tibble(
    predictor_order = seq_along(
      retained
    ),
    predictor = retained
  ),
  file.path(
    out_dir,
    "03_selected_predictors.csv"
  )
)

readr::write_csv(
  model_data,
  file.path(
    out_dir,
    "04_indicator_model_input_64_with_frozen_folds.csv"
  ),
  na = ""
)

readr::write_csv(model_data[,c("HydroID",retained,response_field,"fold_id")], file.path(out_dir,"04_indicator_model_input_with_frozen_folds.csv"))
fit <- fit_formal_frozen_cv(
  data = model_data,
  response_field = response_field,
  candidate_order = candidate64,
  final_feature_order = retained,
  fold_id = model_data$fold_id,
  parameters = parameters,
  correlation_filter = TRUE,
  correlation_threshold = correlation_threshold,
  validation_seed_rule = "fold_plus_partition_sizes"
)


# ======================================================================
# 23. OOF METRICS
# ======================================================================

metrics <- calculate_metrics(
  observed = model_data[[response_field]],
  predicted = fit$oof_prediction
)

current_metrics <- c(
  R2 = metrics$R2[[1]],
  RMSE = metrics$RMSE[[1]],
  MAE = metrics$MAE[[1]],
  Pearson_r = metrics$Pearson_r[[1]]
)


# ======================================================================
# 24. SAVE OOF RESULTS
# ======================================================================

oof_table <- tibble::tibble(
  HydroID = model_data$HydroID,
  fold_id = model_data$fold_id,
  observed = model_data[[response_field]],
  predicted = fit$oof_prediction,
  residual = model_data[[response_field]] -
    fit$oof_prediction
)

readr::write_csv(
  oof_table,
  file.path(
    out_dir,
    "05_indicator_no_coordinate_OOF_predictions.csv"
  )
)

metrics_output <- metrics %>%
  dplyr::mutate(
    final_nrounds = fit$final_nrounds,
    full_data_predictor_count = length(
      retained
    ),
    folds_regenerated = FALSE,
    protocol = "D_foldwise_refilter_fold_plus_partition_sizes"
  )

readr::write_csv(
  metrics_output,
  file.path(
    out_dir,
    "06_indicator_no_coordinate_OOF_performance.csv"
  )
)


# ======================================================================
# 25. SAVE FOLD-SPECIFIC AUDIT
# ======================================================================

fold_summary <- dplyr::bind_rows(
  lapply(
    fit$fold_artifacts,
    function(x) {

      tibble::tibble(
        fold = x$fold,
        validation_seed = x$validation_seed,
        best_iteration = x$best_iteration,
        retained_feature_count = x$retained_feature_count,
        retained_features = paste(
          x$retained_features,
          collapse = ";"
        ),
        n_train_outer = x$n_train_outer,
        n_test_outer = x$n_test_outer,
        n_validation_inner = x$n_validation_inner
      )
    }
  )
)

readr::write_csv(
  fold_summary,
  file.path(
    out_dir,
    "07_indicator_no_coordinate_fold_summary.csv"
  )
)

fold_medians <- dplyr::bind_rows(
  lapply(
    fit$fold_artifacts,
    function(x) {

      tibble::tibble(
        fold = x$fold,
        predictor = names(
          x$training_medians
        ),
        training_fold_median = as.numeric(
          x$training_medians
        )
      )
    }
  )
)

readr::write_csv(
  fold_medians,
  file.path(
    out_dir,
    "08_indicator_no_coordinate_fold_medians.csv"
  )
)

fold_filter_logs <- dplyr::bind_rows(
  lapply(
    fit$fold_artifacts,
    function(x) {

      if (
        is.null(x$filter_log) ||
        nrow(x$filter_log) == 0L
      ) {
        return(NULL)
      }

      dplyr::mutate(
        x$filter_log,
        fold = x$fold,
        .before = 1
      )
    }
  )
)

if (
  nrow(fold_filter_logs) > 0L
) {
  readr::write_csv(
    fold_filter_logs,
    file.path(
      out_dir,
      "08b_indicator_no_coordinate_fold_filter_logs.csv"
    ),
    na = ""
  )
}


# ======================================================================
# 26. SAVE FINAL MODEL
# ======================================================================

full_medians_output <- tibble::tibble(
  predictor = names(
    fit$final_medians
  ),
  full_data_median = as.numeric(
    fit$final_medians
  )
)

readr::write_csv(
  full_medians_output,
  file.path(
    out_dir,
    "09_indicator_no_coordinate_full_medians.csv"
  )
)

current_model_file <- file.path(
  out_dir,
  "10_indicator_no_coordinate_final.xgb"
)

xgboost::xgb.save(
  fit$final_model,
  current_model_file
)


stopifnot(all(is.finite(fit$oof_prediction)), nrow(oof_table)==187L)
print(metrics_output)
