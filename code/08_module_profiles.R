# ============================================================
# Diagnostic-profile construction
#
# Scientific definition:
#
# 1. Use signed SHAP from the 21-predictor module model.
# 2. Only negative SHAP attribution is used for diagnosis.
# 3. Focal attribution is aggregated into four EEQ dimensions:
#      - Landscape configuration
#      - Ecological functioning
#      - Environmental quality
#      - Socioeconomic activity
# 4. Neighborhood + upstream negative attribution across all
#    seven modules defines the combined cross-boundary signal.
# 5. Cross-boundary is NOT a fifth ecological dimension.
# 6. Dominant diagnostic profile = component with the greatest
#    magnitude of negative attribution among:
#      four focal dimensions + combined cross-boundary signal.
# 7. Headwater upstream SHAP is structurally uninterpretable
#    and is excluded completely.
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
shap_dir <- file.path(work,"07_MODEL_RESULTS/module_model_formal_U1")
out_dir <- file.path(work,"09_DIAGNOSTIC_PROFILES")
dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

in_long <- file.path(
  shap_dir,
  "09_formal_SHAP_long.csv"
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

out_cross_summary <- file.path(
  out_dir,
  "04_cross_boundary_summary.csv"
)

out_context_summary <- file.path(
  out_dir,
  "05_cross_boundary_context_composition.csv"
)

out_headwater_qa <- file.path(
  out_dir,
  "06_headwater_exclusion_QA.csv"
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
# 2. Read signed SHAP and adapt the formal 21-predictor schema
# ============================================================

if (!file.exists(in_long)) {
  stop(
    "Signed SHAP long table not found:\n",
    in_long
  )
}

input <- readr::read_csv(
  in_long,
  show_col_types = FALSE
)

cat("INPUT:\n")
cat(in_long, "\n")
cat("names(input):\n")
print(names(input))

required_input_cols <- c(
  "HydroID",
  "feature",
  "shap_value",
  "feature_value",
  "spatial_context"
)
missing_input_cols <- setdiff(required_input_cols, names(input))
if (length(missing_input_cols) > 0) {
  stop(
    "Missing formal input columns:\n",
    paste(missing_input_cols, collapse = ", ")
  )
}

constraint_ref_path <- file.path(root,"data/01_SOURCE_DATA/headwater_status.csv")
feature_ref_path <- file.path(
  shap_dir,
  "02_formal_feature_list.csv"
)

if (!file.exists(constraint_ref_path)) {
  stop("Missing formal HydroID metadata:\n", constraint_ref_path)
}
if (!file.exists(feature_ref_path)) {
  stop("Missing formal feature metadata:\n", feature_ref_path)
}

constraint_ref <- readr::read_csv(
  constraint_ref_path,
  show_col_types = FALSE
) %>%
  select(HydroID, is_headwater)

feature_ref <- readr::read_csv(
  feature_ref_path,
  show_col_types = FALSE
)

if (!all(c("feature", "spatial_context") %in% names(feature_ref))) {
  stop("Formal feature metadata lacks feature/spatial_context columns.")
}

formal_feature_meta <- feature_ref %>%
  mutate(
    base_feature = str_remove(
      feature,
      "(_lag_Q|_lag_U1)$"
    )
  ) %>%
  transmute(
    feature,
    base_feature,
    feature_context = spatial_context,
    eeq_dimension = case_when(
      str_starts(base_feature, "Pat_") ~
        "landscape configuration",
      base_feature == "Pro_EcoS" ~
        "ecological functioning",
      base_feature == "Pro_EnvS" ~
        "environmental quality",
      base_feature == "Pro_SES" ~
        "socioeconomic activity",
      TRUE ~ NA_character_
    )
  )

if (any(is.na(formal_feature_meta$eeq_dimension))) {
  stop("Could not map all formal predictors to EEQ dimensions.")
}

# Input-only field bridge. No SHAP values are recalculated.
shap <- input %>%
  transmute(
    HydroID = as.integer(HydroID),
    feature = as.character(feature),
    predictor = as.character(feature),
    SHAP_value = as.numeric(shap_value),
    shap_value = as.numeric(shap_value),
    feature_value = as.numeric(feature_value),
    spatial_context = case_when(
      spatial_context == "local" ~ "focal",
      spatial_context == "neighboring" ~ "neighborhood",
      spatial_context == "upstream" ~ "upstream",
      TRUE ~ as.character(spatial_context)
    )
  ) %>%
  left_join(
    constraint_ref,
    by = "HydroID"
  ) %>%
  left_join(
    formal_feature_meta %>%
      select(
        feature,
        base_feature,
        eeq_dimension
      ),
    by = "feature"
  ) %>%
  mutate(
    eligible_for_interpretation = !(
      is_headwater & spatial_context == "upstream"
    )
  )

required_cols <- c(
  "HydroID",
  "is_headwater",
  "feature",
  "predictor",
  "SHAP_value",
  "shap_value",
  "feature_value",
  "spatial_context",
  "base_feature",
  "eeq_dimension",
  "eligible_for_interpretation"
)

missing_cols <- setdiff(
  required_cols,
  names(shap)
)

if (length(missing_cols) > 0) {
  stop(
    "Missing adapted columns:\n",
    paste(missing_cols, collapse = ", ")
  )
}

cat("Adapted names(input):\n")
print(names(shap))
cat("Rows:", nrow(shap), "\n")
cat("HydroID:", n_distinct(shap$HydroID), "\n")
cat("Predictor:", n_distinct(shap$predictor), "\n")
cat("Fields:", paste(names(shap), collapse = ", "), "\n")
cat("spatial_context distribution (normalized):\n")
print(shap %>% count(spatial_context))
cat("SHAP_value exists: YES\n\n")

expected_n_hydroid <- 187
expected_n_predictors <- 21
expected_n_rows <- expected_n_hydroid * expected_n_predictors

if (nrow(shap) != expected_n_rows) {
  stop("Expected ", expected_n_rows, " SHAP rows, found ", nrow(shap))
}

if (n_distinct(shap$HydroID) != expected_n_hydroid) {
  stop(
    "Expected ", expected_n_hydroid,
    " HydroIDs, found ", n_distinct(shap$HydroID)
  )
}

if (n_distinct(shap$predictor) != expected_n_predictors) {
  stop(
    "Expected ", expected_n_predictors,
    " predictors, found ", n_distinct(shap$predictor)
  )
}

if (any(is.na(shap$is_headwater))) {
  stop("is_headwater contains missing values.")
}

if (
  any(
    is.na(shap$eeq_dimension) |
      trimws(shap$eeq_dimension) == ""
  )
) {
  stop("eeq_dimension contains missing values.")
}

if (any(is.na(shap$SHAP_value))) {
  stop("SHAP_value contains missing values.")
}

# 3. Structural QA
# ============================================================

if (n_distinct(shap$HydroID) != 187) {
  stop(
    "Expected 187 HydroIDs, found ",
    n_distinct(shap$HydroID)
  )
}

if (nrow(shap) != expected_n_rows) {
  stop(
    "Expected ",
    expected_n_rows,
    " SHAP rows, found ",
    nrow(shap)
  )
}

hydro_qa <- shap %>%
  distinct(
    HydroID,
    is_headwater
  )

if (sum(hydro_qa$is_headwater) != 97) {
  stop(
    "Expected 97 headwaters, found ",
    sum(hydro_qa$is_headwater)
  )
}

if (sum(!hydro_qa$is_headwater) != 90) {
  stop(
    "Expected 90 non-headwaters."
  )
}


# Every HydroID must have exactly the formal predictor count of feature rows
feature_count_qa <- shap %>%
  count(HydroID)

if (any(feature_count_qa$n != expected_n_predictors)) {
  stop(
    "At least one HydroID does not have exactly ",
    expected_n_predictors,
    " formal SHAP features."
  )
}


# ============================================================
# 4. Explicitly exclude headwater upstream attribution
# ============================================================

headwater_upstream_rows <- shap %>%
  filter(
    is_headwater,
    spatial_context == "upstream"
  )

n_upstream_predictors <- shap %>%
  filter(
    spatial_context == "upstream"
  ) %>%
  distinct(feature) %>%
  nrow()

expected_headwater_upstream_rows <-
  97 * n_upstream_predictors

if (
  nrow(headwater_upstream_rows) !=
    expected_headwater_upstream_rows
) {
  stop(
    "Unexpected headwater-upstream row count: ",
    nrow(headwater_upstream_rows)
  )
}


nonheadwater_ineligible <- shap %>%
  filter(
    !is_headwater,
    !eligible_for_interpretation
  )

if (nrow(nonheadwater_ineligible) > 0) {
  stop(
    "Non-headwater SHAP rows unexpectedly marked ineligible."
  )
}


headwater_qa <- tibble::tibble(
  check = c(
    "n_HydroID",
    "n_headwaters",
    "n_nonheadwaters",
    "headwater_upstream_rows",
    "expected_headwater_upstream_rows",
    "nonheadwater_ineligible_rows",
    "headwater_upstream_interpreted"
  ),
  value = c(
    "187",
    "97",
    "90",
    as.character(nrow(headwater_upstream_rows)),
    as.character(expected_headwater_upstream_rows),
    as.character(nrow(nonheadwater_ineligible)),
    "NO"
  )
)

readr::write_csv(
  headwater_qa,
  out_headwater_qa
)


# Keep only interpretable SHAP rows
shap_interpretable <- shap %>%
  filter(
    eligible_for_interpretation
  )


# ============================================================
# 5. Convert negative SHAP to diagnostic magnitude
# ============================================================

# Numerical zero tolerance.
eps <- 1e-12

shap_interpretable <- shap_interpretable %>%
  mutate(
    negative_attribution = if_else(
      shap_value < -eps,
      -shap_value,
      0
    )
  )


# ============================================================
# 6. Four focal EEQ dimensions
# ============================================================

focal <- shap_interpretable %>%
  filter(
    spatial_context == "focal"
  )


# Ensure dimensions are exactly those expected
expected_dimensions <- c(
  "landscape configuration",
  "ecological functioning",
  "environmental quality",
  "socioeconomic activity"
)

actual_dimensions <- sort(
  unique(
    focal$eeq_dimension[
      !is.na(focal$eeq_dimension)
    ]
  )
)

if (
  !setequal(
    actual_dimensions,
    expected_dimensions
  )
) {
  stop(
    "Unexpected focal EEQ dimensions:\n",
    paste(actual_dimensions, collapse = ", ")
  )
}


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
  ) %>%
  rename(
    focal_landscape =
      `landscape configuration`,
    focal_ecological_functioning =
      `ecological functioning`,
    focal_environmental_quality =
      `environmental quality`,
    focal_socioeconomic_activity =
      `socioeconomic activity`
  )


# ============================================================
# 7. Neighborhood and upstream negative attribution
# ============================================================

context_component_observed <- shap_interpretable %>%
  filter(
    spatial_context %in%
      c(
        "neighborhood",
        "upstream"
      )
  ) %>%
  group_by(
    HydroID,
    is_headwater,
    spatial_context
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
    names_from = spatial_context,
    values_from = negative_attribution
  )

for (
  context_name in
    c("neighborhood", "upstream")
) {
  if (
    !context_name %in%
      names(context_component_observed)
  ) {
    context_component_observed[[context_name]] <-
      numeric(nrow(context_component_observed))
  }
}

# Because headwater upstream rows were removed,
# upstream is structurally undefined, NOT zero.
context_component <- shap_interpretable %>%
  distinct(
    HydroID,
    is_headwater
  ) %>%
  left_join(
    context_component_observed,
    by = c(
      "HydroID",
      "is_headwater"
    )
  ) %>%
  mutate(
    neighborhood = replace_na(
      neighborhood,
      0
    ),
    upstream = if_else(
      is_headwater,
      NA_real_,
      replace_na(
        upstream,
        0
      )
    )
  )


# ============================================================
# 8. Merge diagnostic components
# ============================================================

components <- focal_dimension %>%
  left_join(
    context_component,
    by = c(
      "HydroID",
      "is_headwater"
    )
  ) %>%
  mutate(

    neighborhood_negative =
      neighborhood,

    upstream_negative =
      upstream,

    # Headwater:
    # cross-boundary signal contains neighborhood only.
    #
    # Non-headwater:
    # neighborhood + upstream.
    cross_boundary_negative = if_else(
      is_headwater,
      neighborhood_negative,
      neighborhood_negative +
        upstream_negative
    ),

    focal_negative_total =
      focal_landscape +
      focal_ecological_functioning +
      focal_environmental_quality +
      focal_socioeconomic_activity,

    total_negative_attribution =
      focal_negative_total +
      cross_boundary_negative,

    cross_boundary_relative_share =
      if_else(
        total_negative_attribution > eps,
        cross_boundary_negative /
          total_negative_attribution,
        NA_real_
      ),

    # Composition of the cross-boundary signal
    neighborhood_share = case_when(

      cross_boundary_negative <= eps ~
        NA_real_,

      is_headwater ~
        1,

      TRUE ~
        neighborhood_negative /
          cross_boundary_negative
    ),

    upstream_share = case_when(

      is_headwater ~
        NA_real_,

      cross_boundary_negative <= eps ~
        NA_real_,

      TRUE ~
        upstream_negative /
          cross_boundary_negative
    )

  ) %>%
  select(
    HydroID,
    is_headwater,
    focal_landscape,
    focal_ecological_functioning,
    focal_environmental_quality,
    focal_socioeconomic_activity,
    neighborhood_negative,
    upstream_negative,
    cross_boundary_negative,
    focal_negative_total,
    total_negative_attribution,
    cross_boundary_relative_share,
    neighborhood_share,
    upstream_share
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
    focal_socioeconomic_activity,
    cross_boundary_negative
  ) %>%
  pivot_longer(
    cols = c(
      focal_landscape,
      focal_ecological_functioning,
      focal_environmental_quality,
      focal_socioeconomic_activity,
      cross_boundary_negative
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

      component ==
        "cross_boundary_negative" ~
        "Cross-boundary dominant",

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
      ),

    cross_boundary_dominant =
      dominant_diagnostic_profile ==
        "Cross-boundary dominant"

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
  "Cross-boundary dominant",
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
# 12. Cross-boundary continuous summaries
# ============================================================

qfun <- function(x, p) {
  as.numeric(
    quantile(
      x,
      p,
      na.rm = TRUE,
      names = FALSE
    )
  )
}


cross_summary <- profiles %>%
  summarise(

    n = n(),

    n_cross_boundary_dominant =
      sum(
        cross_boundary_dominant,
        na.rm = TRUE
      ),

    mean_cross_boundary_negative =
      mean(
        cross_boundary_negative,
        na.rm = TRUE
      ),

    median_cross_boundary_negative =
      median(
        cross_boundary_negative,
        na.rm = TRUE
      ),

    q25_cross_boundary_negative =
      qfun(
        cross_boundary_negative,
        0.25
      ),

    q75_cross_boundary_negative =
      qfun(
        cross_boundary_negative,
        0.75
      ),

    mean_cross_boundary_relative_share =
      mean(
        cross_boundary_relative_share,
        na.rm = TRUE
      ),

    median_cross_boundary_relative_share =
      median(
        cross_boundary_relative_share,
        na.rm = TRUE
      ),

    q25_cross_boundary_relative_share =
      qfun(
        cross_boundary_relative_share,
        0.25
      ),

    q75_cross_boundary_relative_share =
      qfun(
        cross_boundary_relative_share,
        0.75
      )
  )


readr::write_csv(
  cross_summary,
  out_cross_summary,
  na = ""
)


# ============================================================
# 13. Neighborhood/upstream composition
# ============================================================

context_summary <- bind_rows(

  profiles %>%
    filter(is_headwater) %>%
    summarise(
      group = "Headwaters",
      n = n(),
      n_with_cross_boundary_signal =
        sum(
          cross_boundary_negative > eps,
          na.rm = TRUE
        ),
      mean_neighborhood_share =
        mean(
          neighborhood_share,
          na.rm = TRUE
        ),
      median_neighborhood_share =
        median(
          neighborhood_share,
          na.rm = TRUE
        ),
      mean_upstream_share =
        NA_real_,
      median_upstream_share =
        NA_real_
    ),

  profiles %>%
    filter(!is_headwater) %>%
    summarise(
      group = "Non-headwaters",
      n = n(),
      n_with_cross_boundary_signal =
        sum(
          cross_boundary_negative > eps,
          na.rm = TRUE
        ),
      mean_neighborhood_share =
        mean(
          neighborhood_share,
          na.rm = TRUE
        ),
      median_neighborhood_share =
        median(
          neighborhood_share,
          na.rm = TRUE
        ),
      mean_upstream_share =
        mean(
          upstream_share,
          na.rm = TRUE
        ),
      median_upstream_share =
        median(
          upstream_share,
          na.rm = TRUE
        )
    )

)


readr::write_csv(
  context_summary,
  out_context_summary,
  na = ""
)


# ============================================================
# 14. Final QA
# ============================================================

if (nrow(profiles) != 187) {
  stop(
    "Final profile table does not contain 187 rows."
  )
}


if (
  sum(profile_counts$n) != 187
) {
  stop(
    "Profile counts do not sum to 187."
  )
}


if (
  any(
    profiles$cross_boundary_negative <
      -eps,
    na.rm = TRUE
  )
) {
  stop(
    "Negative magnitude cannot be < 0."
  )
}


# Non-headwater composition must sum to one
nonhead_comp_qa <- profiles %>%
  filter(
    !is_headwater,
    cross_boundary_negative > eps
  ) %>%
  mutate(
    composition_sum =
      neighborhood_share +
      upstream_share
  )


max_context_share_error <- if (
  nrow(nonhead_comp_qa) > 0
) {
  max(
    abs(
      nonhead_comp_qa$composition_sum -
        1
    ),
    na.rm = TRUE
  )
} else {
  NA_real_
}


if (
  is.finite(max_context_share_error) &&
    max_context_share_error > 1e-10
) {
  stop(
    "Neighborhood + upstream shares do not sum to 1."
  )
}


# Headwater upstream must remain NA
if (
  any(
    !is.na(
      profiles$upstream_negative[
        profiles$is_headwater
      ]
    )
  )
) {
  stop(
    "Headwater upstream attribution was not kept structurally undefined."
  )
}


qa <- tibble::tibble(

  check = c(

    "HydroID_rows",
    "unique_HydroID",
    "headwaters",
    "nonheadwaters",
    "SHAP_input_rows",
    "headwater_upstream_rows_excluded",
    "true_dominant_profile_ties",
    "profile_counts_sum",
    "undefined_profiles",
    "cross_boundary_dominant_profiles",
    "max_nonheadwater_context_share_sum_error",
    "headwater_upstream_attribution_defined",
    "diagnostic_profile_method",
    "cross_boundary_is_fifth_ecological_dimension"

  ),

  value = c(

    as.character(
      nrow(profiles)
    ),

    as.character(
      n_distinct(
        profiles$HydroID
      )
    ),

    as.character(
      sum(
        profiles$is_headwater
      )
    ),

    as.character(
      sum(
        !profiles$is_headwater
      )
    ),

    as.character(
      nrow(shap)
    ),

    as.character(
      nrow(
        headwater_upstream_rows
      )
    ),

    as.character(
      n_true_ties
    ),

    as.character(
      sum(
        profile_counts$n
      )
    ),

    as.character(
      sum(
        profiles$dominant_diagnostic_profile ==
          "Undefined"
      )
    ),

    as.character(
      sum(
        profiles$cross_boundary_dominant,
        na.rm = TRUE
      )
    ),

    format(
      max_context_share_error,
      scientific = TRUE,
      digits = 16
    ),

    "NO",

    paste0(
      "Four focal EEQ dimensions + ",
      "combined cross-boundary signal"
    ),

    "NO"

  )

)


readr::write_csv(
  qa,
  out_global_qa,
  na = ""
)


# ============================================================
# 15. Console report
# ============================================================

cat("\n")
cat("====================================================\n")
cat("DIAGNOSTIC PROFILE CONSTRUCTION COMPLETE\n")
cat("====================================================\n\n")

print(
  profile_counts
)

cat("\nHeadwaters = ",
    sum(profiles$is_headwater),
    "\n",
    sep = "")

cat("Non-headwaters = ",
    sum(!profiles$is_headwater),
    "\n",
    sep = "")

cat(
  "Dominant-profile ties = ",
  n_true_ties,
  "\n",
  sep = ""
)

cat(
  "Cross-boundary dominant = ",
  sum(
    profiles$cross_boundary_dominant,
    na.rm = TRUE
  ),
  "\n",
  sep = ""
)

cat(
  "Undefined = ",
  sum(
    profiles$dominant_diagnostic_profile ==
      "Undefined"
  ),
  "\n",
  sep = ""
)

cat(
  "\nMedian cross-boundary relative share = ",
  round(
    median(
      profiles$cross_boundary_relative_share,
      na.rm = TRUE
    ),
    6
  ),
  "\n",
  sep = ""
)

cat(
  "Maximum non-headwater context-composition error = ",
  format(
    max_context_share_error,
    scientific = TRUE
  ),
  "\n",
  sep = ""
)

cat("\nOutput directory:\n")
cat(out_dir, "\n")

cat("\nDIAGNOSTIC_PROFILE_BUILD = PASS\n")
cat("HEADWATER_UPSTREAM_EXCLUSION = PASS\n")
cat("CROSS_BOUNDARY_AS_SPATIAL_SIGNAL = PASS\n")
cat("READY_FOR_ECR_COMPARISON = YES\n")

cat("====================================================\n")
