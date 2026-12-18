# ============================================================
# Diagnostic-profile construction
#
# Scientific definition:
#
# 1. Use SHAP from the current 06C indicator-level model.
# 2. Only negative SHAP attribution is used for diagnosis.
# 3. Focal attribution is aggregated into four EEQ dimensions:
#      - Landscape configuration
#      - Ecological functioning
#      - Environmental quality
#      - Socioeconomic activity
# 4. Dominant indicator profile is the greatest negative attribution
#    among the four local EEQ dimensions; existing tie and Undefined
#    rules are retained. Headwater status is descriptive metadata.
#
# No model fitting.
# No SHAP recalculation.
# No ECR analysis.
# ============================================================

rm(list = ls())


# ============================================================
# 0. Packages
# ============================================================

pkgs <- c(
  "dplyr",
  "readr",
  "tidyr",
  "stringr",
  "tibble"
)

missing_pkgs <- pkgs[
  !pkgs %in% rownames(installed.packages())
]

if (length(missing_pkgs) > 0) {
  stop(
    "Missing packages: ",
    paste(missing_pkgs, collapse = ", ")
  )
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
  library(stringr)
  library(tibble)
})


# ============================================================
# 1. Paths
# ============================================================

source(file.path(Sys.getenv("EEQI_ROOT"), "code", "paths.R"), encoding = "UTF-8")
source_root <- work
shap_dir <- file.path(source_root, "08_SHAP/indicator_model_no_coordinate")
out_dir <- file.path(work, "09_DIAGNOSTIC_PROFILES/indicator_model_no_coordinate")
dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


in_long <- file.path(
  shap_dir,
  "03_no_coordinate_SHAP_long.csv"
)



# Outputs
out_profile <- file.path(
  out_dir,
  "01_subwatershed_diagnostic_profiles.csv"
)

out_components <- file.path(
  out_dir,
  "02_negative_attribution_components.csv"
)

out_counts <- file.path(
  out_dir,
  "03_dominant_profile_counts.csv"
)


out_tie_qa <- file.path(
  out_dir,
  "07_dominant_profile_tie_QA.csv"
)

out_global_qa <- file.path(
  out_dir,
  "08_diagnostic_profile_FINAL_QA.csv"
)


# ============================================================
# 2. Read signed SHAP
# ============================================================

if (!file.exists(in_long)) {
  stop(
    "Signed SHAP long table not found:\n",
    in_long
  )
}

shap_long <- readr::read_csv(
  in_long,
  show_col_types = FALSE
)

print(names(shap_long))
print(table(is.na(shap_long$eeq_dimension)))

shap <- shap_long


if (!"is_headwater" %in% names(shap)) {
  stop("Missing is_headwater. Please regenerate 06C SHAP table with spatial-context metadata.")
}

if (!"spatial_context" %in% names(shap)) {
  stop("Missing spatial_context. Please regenerate 06C SHAP table with spatial-context metadata.")
}

if (!"eeq_dimension" %in% names(shap_long)) {
  stop("Missing eeq_dimension. Please regenerate 06C SHAP table with EEQ dimension mapping.")
}

if (!"eeq_dimension" %in% names(shap)) {
  stop("eeq_dimension was not retained after SHAP input transformations.")
}


required_cols <- c(
  "HydroID",
  "is_headwater",
  "predictor",
  "SHAP_value",
  "model_value",
  "spatial_context",
  "eeq_dimension",
  "domain",
  "original_value",
  "abs_SHAP"
)

missing_cols <- setdiff(
  required_cols,
  names(shap)
)

if (length(missing_cols) > 0) {
  stop(
    "Missing columns:\n",
    paste(missing_cols, collapse = ", ")
  )
}


# ============================================================
# 3. Structural QA
# ============================================================

if (n_distinct(shap$HydroID) != 187) {
  stop(
    "Expected 187 HydroIDs, found ",
    n_distinct(shap$HydroID)
  )
}

n_hydroid <- dplyr::n_distinct(shap$HydroID)
expected_features <- length(unique(shap$predictor))

feature_count_qa <- shap %>%
  count(HydroID)

min_features <- min(feature_count_qa$n)
max_features <- max(feature_count_qa$n)
expected_rows <- n_hydroid * expected_features
observed_rows <- nrow(shap)

cat("HydroID count: ", n_hydroid, "\n", sep = "")
cat("Predictor count: ", expected_features, "\n", sep = "")
cat("Expected features per HydroID: ", expected_features, "\n", sep = "")
cat("Minimum features: ", min_features, "\n", sep = "")
cat("Maximum features: ", max_features, "\n", sep = "")
cat("Expected total rows: ", expected_rows, "\n", sep = "")
cat("Observed total rows: ", observed_rows, "\n", sep = "")

if (observed_rows != expected_rows) {
  stop(
    "Expected ",
    expected_rows,
    " SHAP rows, found ",
    observed_rows
  )
}

if (any(feature_count_qa$n != expected_features)) {
  stop(
    "At least one HydroID does not have exactly ",
    expected_features,
    " SHAP features."
  )
}


hydro_qa <- shap %>%
  distinct(
    HydroID,
    is_headwater
  )

n_headwaters <- sum(hydro_qa$is_headwater)
n_nonheadwaters <- sum(!hydro_qa$is_headwater)


# ============================================================
# 4. Indicator metadata validation
# ============================================================

if (
  anyNA(shap$HydroID) || anyNA(shap$predictor) ||
  anyDuplicated(shap[c("HydroID", "predictor")]) ||
  any(!is.finite(shap$SHAP_value)) ||
  anyNA(shap$is_headwater) || !is.logical(shap$is_headwater) ||
  nrow(hydro_qa) != n_hydroid
) {
  stop("Invalid indicator keys, SHAP values, or headwater metadata.")
}

if (
  anyNA(shap$eeq_dimension) || anyNA(shap$domain) ||
  any(!nzchar(shap$eeq_dimension)) ||
  any(!is.finite(shap$abs_SHAP))
) {
  stop("Missing dimension/domain metadata or absolute SHAP values.")
}

if (
  anyNA(shap$spatial_context) ||
  !all(shap$spatial_context %in% c("local", "focal"))
) {
  stop("Indicator diagnostic input must contain local/focal SHAP only.")
}

cat("is_headwater distribution (HydroID):\n")
print(table(hydro_qa$is_headwater))
cat("spatial_context distribution (SHAP rows):\n")
print(table(shap$spatial_context))

shap_interpretable <- shap

# ============================================================
# 5. Convert negative SHAP to diagnostic magnitude
# ============================================================

# Numerical zero tolerance.
eps <- 1e-12

shap_interpretable <- shap_interpretable %>%
  mutate(
    negative_attribution = if_else(
      SHAP_value < -eps,
      -SHAP_value,
      0
    )
  )


# ============================================================
# 6. EEQ dimensions
# ============================================================

cat("unique(spatial_context):\n")
print(unique(shap_interpretable$spatial_context))

if ("focal" %in% unique(shap_interpretable$spatial_context)) {
  diagnostic_shap <- shap_interpretable %>%
    filter(spatial_context == "focal")
  context_label <- "focal"
} else {
  diagnostic_shap <- shap_interpretable %>%
    filter(spatial_context == "local")
  context_label <- "local"
}

if (nrow(diagnostic_shap) == 0L) {
  stop("No focal or local SHAP rows available for dimension summaries.")
}

focal <- diagnostic_shap
cat("selected_context:\n", context_label, "\n", sep = "")
cat("SPATIAL_CONTEXT_INTERFACE_QA = PASS\n")


actual_dimensions <- sort(
  unique(
    shap$eeq_dimension[
      !is.na(shap$eeq_dimension)
    ]
  )
)

cat("unique eeq_dimension values:\n")
print(actual_dimensions)

if (length(actual_dimensions) == 0L) {
  stop(
    "No non-missing eeq_dimension values found."
  )
}

cat("EEQ_DIMENSION_QA = PASS\n")


focal_dimension <- focal %>%
  group_by(
    HydroID,
    is_headwater,
    eeq_dimension
  ) %>%
  summarise(
    negative_attribution =
      sum(
        negative_attribution,
        na.rm = TRUE
      ),
    .groups = "drop"
  ) %>%
  pivot_wider(
    names_from = eeq_dimension,
    values_from = negative_attribution,
    values_fill = 0
  )

dimension_column_map <- stats::setNames(
  vapply(
    actual_dimensions,
    function(dimension) {
      switch(
        dimension,
        "landscape configuration" = "focal_landscape",
        "ecological functioning" = "focal_ecological_functioning",
        "environmental quality" = "focal_environmental_quality",
        "socioeconomic activity" = "focal_socioeconomic_activity",
        NA_character_
      )
    },
    character(1)
  ),
  actual_dimensions
)

if (anyNA(dimension_column_map)) {
  stop(
    "Unsupported eeq_dimension value(s): ",
    paste(names(dimension_column_map)[is.na(dimension_column_map)], collapse = ", ")
  )
}

missing_dimension_columns <- setdiff(
  names(dimension_column_map),
  names(focal_dimension)
)

if (length(missing_dimension_columns) > 0L) {
  stop(
    "Missing dimension column(s) after pivot_wider(): ",
    paste(missing_dimension_columns, collapse = ", ")
  )
}

focal_dimension <- focal_dimension %>%
  rename(
    !!!setNames(
      rlang::syms(names(dimension_column_map)),
      unname(dimension_column_map)
    )
  )

cat("DIMENSION_COLUMN_INTERFACE_QA = PASS\n")


# ============================================================
# 7. Local indicator diagnostic components
# ============================================================

components <- focal_dimension %>%
  mutate(
    spatial_context = context_label,
    focal_negative_total =
      focal_landscape +
      focal_ecological_functioning +
      focal_environmental_quality +
      focal_socioeconomic_activity,
    total_negative_attribution = focal_negative_total
  ) %>%
  select(
    HydroID,
    is_headwater,
    spatial_context,
    focal_landscape,
    focal_ecological_functioning,
    focal_environmental_quality,
    focal_socioeconomic_activity,
    focal_negative_total,
    total_negative_attribution
  )

# ============================================================
# 9. Dominant diagnostic profile
# ============================================================

profile_long <- components %>%
  select(
    HydroID,
    is_headwater,
    focal_landscape,
    focal_ecological_functioning,
    focal_environmental_quality,
    focal_socioeconomic_activity
  ) %>%
  pivot_longer(
    cols = c(
      focal_landscape,
      focal_ecological_functioning,
      focal_environmental_quality,
      focal_socioeconomic_activity
    ),
    names_to = "component",
    values_to = "negative_attribution"
  ) %>%
  mutate(
    profile_label = case_when(

      component ==
        "focal_landscape" ~
        "Landscape configuration",

      component ==
        "focal_ecological_functioning" ~
        "Ecological functioning",

      component ==
        "focal_environmental_quality" ~
        "Environmental quality",

      component ==
        "focal_socioeconomic_activity" ~
        "Socioeconomic activity",


      TRUE ~ NA_character_
    )
  )


# ------------------------------------------------------------
# 9.1 Detect ties before assigning profile
# ------------------------------------------------------------

tie_qa <- profile_long %>%
  group_by(HydroID) %>%
  mutate(
    max_negative =
      max(
        negative_attribution,
        na.rm = TRUE
      )
  ) %>%
  summarise(

    max_negative =
      first(max_negative),

    n_max_components =
      sum(
        abs(
          negative_attribution -
            max_negative
        ) <= eps
      ),

    tied_components =
      paste(
        profile_label[
          abs(
            negative_attribution -
              max_negative
          ) <= eps
        ],
        collapse = " | "
      ),

    .groups = "drop"
  ) %>%
  mutate(
    meaningful_negative =
      max_negative > eps,

    true_tie =
      meaningful_negative &
      n_max_components > 1
  )


readr::write_csv(
  tie_qa,
  out_tie_qa,
  na = ""
)


n_true_ties <- sum(
  tie_qa$true_tie,
  na.rm = TRUE
)

if (n_true_ties > 0) {
  stop(
    "Dominant diagnostic-profile ties detected in ",
    n_true_ties,
    " subwatersheds. Review 07_dominant_profile_tie_QA.csv before proceeding."
  )
}


# ------------------------------------------------------------
# 9.2 Assign final profile
# ------------------------------------------------------------

dominant_profile <- profile_long %>%
  group_by(HydroID) %>%
  arrange(
    desc(negative_attribution),
    .by_group = TRUE
  ) %>%
  slice_head(n = 1) %>%
  ungroup() %>%
  select(
    HydroID,
    dominant_component = component,
    dominant_diagnostic_profile =
      profile_label,
    dominant_negative_attribution =
      negative_attribution
  )


profiles <- components %>%
  left_join(
    dominant_profile,
    by = "HydroID"
  ) %>%
  mutate(

    dominant_diagnostic_profile =
      if_else(
        total_negative_attribution <= eps,
        "Undefined",
        dominant_diagnostic_profile
      ),

    dominant_component =
      if_else(
        total_negative_attribution <= eps,
        NA_character_,
        dominant_component
      ),

    dominant_negative_attribution =
      if_else(
        total_negative_attribution <= eps,
        NA_real_,
        dominant_negative_attribution
      )

  )


# ============================================================
# 10. Output profile table
# ============================================================

readr::write_csv(
  profiles,
  out_profile,
  na = ""
)

readr::write_csv(
  components,
  out_components,
  na = ""
)


# ============================================================
# 11. Dominant profile counts
# ============================================================

profile_order <- c(
  "Landscape configuration",
  "Ecological functioning",
  "Environmental quality",
  "Socioeconomic activity",
  "Undefined"
)


profile_counts <- profiles %>%
  mutate(
    dominant_diagnostic_profile =
      factor(
        dominant_diagnostic_profile,
        levels = profile_order
      )
  ) %>%
  count(
    dominant_diagnostic_profile,
    .drop = FALSE,
    name = "n"
  ) %>%
  mutate(
    total = nrow(profiles),
    percent = 100 * n / total
  )


readr::write_csv(
  profile_counts,
  out_counts,
  na = ""
)


# ============================================================
# 12. Final indicator QA
# ============================================================

if (nrow(profiles) != n_hydroid || n_distinct(profiles$HydroID) != n_hydroid) {
  stop("Final profile table does not cover every input HydroID exactly once.")
}
if (sum(profile_counts$n) != n_hydroid) {
  stop("Profile counts do not sum to the input HydroID count.")
}

if (
  anyNA(profiles$dominant_diagnostic_profile) ||
  any(!is.finite(profiles$total_negative_attribution)) ||
  any(profiles$total_negative_attribution < -eps)
) {
  stop("Invalid indicator diagnostic profile values.")
}

qa <- tibble::tibble(
  check = c(
    "input_SHAP_file", "HydroID_rows", "unique_HydroID", "predictor_count",
    "SHAP_input_rows", "headwaters", "nonheadwaters", "selected_context",
    "EEQ_dimensions", "true_dominant_profile_ties", "profile_counts_sum",
    "undefined_profiles", "diagnostic_profile_method",
    "SPATIAL_CONTEXT_INTERFACE_QA", "EEQ_DIMENSION_QA",
    "DIMENSION_COLUMN_INTERFACE_QA", "INDICATOR_DIAGNOSTIC_PROFILE_BUILD"
  ),
  value = c(
    substring(in_long, nchar(source_root) + 2L), as.character(nrow(profiles)),
    as.character(n_distinct(profiles$HydroID)), as.character(expected_features),
    as.character(nrow(shap)), as.character(n_headwaters),
    as.character(n_nonheadwaters), context_label,
    paste(actual_dimensions, collapse = " | "), as.character(n_true_ties),
    as.character(sum(profile_counts$n)),
    as.character(sum(profiles$dominant_diagnostic_profile == "Undefined")),
    "Four local indicator EEQ dimensions; negative SHAP attribution",
    "PASS", "PASS", "PASS", "PASS"
  )
)

readr::write_csv(qa, out_global_qa, na = "")

cat("\nINDICATOR DIAGNOSTIC PROFILE CONSTRUCTION COMPLETE\n")
print(profile_counts)
cat("\nOutput directory:\n", out_dir, "\n", sep = "")
cat("INDICATOR_DIAGNOSTIC_PROFILE_BUILD = PASS\n")
