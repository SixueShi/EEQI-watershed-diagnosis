# ============================================================
# ECR functional-context comparison
#
# INPUTS:
#   1. Final diagnostic profiles
#   2. Five-group ECR context assignment
#      (HydroID + ECR_context only)
#
# ANALYSES:
#   A. Dominant diagnostic-profile composition
#      - Monte Carlo permutation contingency-table test
#      - Cramer's V
#
#   B. Relative cross-boundary share
#      - Kruskal-Wallis
#      - epsilon-squared
#      - pairwise Wilcoxon with Holm adjustment
#
#   C. Absolute cross-boundary negative attribution
#      - Kruskal-Wallis
#      - epsilon-squared
#      - pairwise Wilcoxon with Holm adjustment
#
#   D. Neighborhood / upstream composition
#      - descriptive only
#
# IMPORTANT:
#   - ECR enters only AFTER diagnostic-profile construction.
#   - ECR does NOT enter EEQI or XGBoost fitting.
#   - Cross-boundary is a spatial-context signal,
#     NOT a fifth ecological dimension.
#   - Headwater upstream attribution remains structurally undefined.
#   - No model fitting.
#   - No SHAP recalculation.
#   - Restricted ECR geometry is NOT read by this script.
#   - Public ECR analysis begins from the frozen HydroID-level
#     functional-context assignment.
# ============================================================

rm(list = ls())


# ============================================================
# 0. Packages
# ============================================================

pkgs <- c(
  "dplyr",
  "readr",
  "tidyr",
  "tibble",
  "stringr"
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
  library(tibble)
  library(stringr)
})


normalize_hydroid <- function(x) {

  x <- trimws(as.character(x))

  x <- sub(
    "\\.0$",
    "",
    x
  )

  x
}


# ============================================================
# 1. Paths
# ============================================================

source(file.path(Sys.getenv("EEQI_ROOT"), "code", "paths.R"), encoding = "UTF-8")
profile_file <- file.path(work,"09_DIAGNOSTIC_PROFILES/01_subwatershed_diagnostic_profiles.csv")
ecr_file <- file.path(root,"data/01_SOURCE_DATA/ecr/ECR_context_assignment_final_PUBLIC.csv")
out_dir <- file.path(work,"10_ECR_ANALYSIS")
dir.create(
  out_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


# ============================================================
# 2. Output files
# ============================================================

out_merged <- file.path(
  out_dir,
  "01_ECR_diagnostic_merged_187.csv"
)

out_profile_counts <- file.path(
  out_dir,
  "02_ECR_profile_contingency_counts.csv"
)

out_profile_percent <- file.path(
  out_dir,
  "03_ECR_profile_percent_within_context.csv"
)

out_profile_test <- file.path(
  out_dir,
  "04_ECR_profile_association_test.csv"
)

out_profile_test_sens <- file.path(
  out_dir,
  "05_ECR_profile_association_sensitivity_exclude_Undefined.csv"
)

out_rel_summary <- file.path(
  out_dir,
  "06_relative_cross_boundary_group_summary.csv"
)

out_rel_kw <- file.path(
  out_dir,
  "07_relative_cross_boundary_KW.csv"
)

out_rel_pairwise <- file.path(
  out_dir,
  "08_relative_cross_boundary_pairwise_Holm.csv"
)

out_abs_summary <- file.path(
  out_dir,
  "09_absolute_cross_boundary_group_summary.csv"
)

out_abs_kw <- file.path(
  out_dir,
  "10_absolute_cross_boundary_KW.csv"
)

out_abs_pairwise <- file.path(
  out_dir,
  "11_absolute_cross_boundary_pairwise_Holm.csv"
)

out_context_desc <- file.path(
  out_dir,
  "12_neighborhood_upstream_composition_descriptive.csv"
)

out_ecr_counts <- file.path(
  out_dir,
  "13_ECR_group_counts_QA.csv"
)

out_final_qa <- file.path(
  out_dir,
  "14_ECR_FINAL_QA.csv"
)


# ============================================================
# 3. Fixed levels
# ============================================================

ecr_levels <- c(
  "Water-source conservation",
  "Soil and water conservation",
  "Biodiversity conservation",
  "Windbreak and sand fixation",
  "Non-ECR"
)

profile_levels <- c(
  "Landscape configuration",
  "Ecological functioning",
  "Environmental quality",
  "Socioeconomic activity",
  "Cross-boundary dominant",
  "Undefined"
)

expected_ecr_counts <- c(
  "Water-source conservation" = 49,
  "Soil and water conservation" = 81,
  "Biodiversity conservation" = 26,
  "Windbreak and sand fixation" = 15,
  "Non-ECR" = 16
)


# ============================================================
# 4. Read inputs
# ============================================================

if (!file.exists(profile_file)) {
  stop(
    "Diagnostic-profile file not found:\n",
    profile_file
  )
}

if (!file.exists(ecr_file)) {
  stop(
    "ECR assignment file not found:\n",
    ecr_file
  )
}

profiles <- readr::read_csv(
  profile_file,
  show_col_types = FALSE
)

ecr <- readr::read_csv(
  ecr_file,
  show_col_types = FALSE
)


profiles <- profiles %>%
  mutate(
    HydroID = normalize_hydroid(HydroID)
  )

ecr <- ecr %>%
  mutate(
    HydroID = normalize_hydroid(HydroID)
  )


# ============================================================
# 5. Input schema QA
# ============================================================

required_profile_cols <- c(
  "HydroID",
  "is_headwater",
  "cross_boundary_negative",
  "cross_boundary_relative_share",
  "neighborhood_share",
  "upstream_share",
  "dominant_diagnostic_profile"
)

missing_profile_cols <- setdiff(
  required_profile_cols,
  names(profiles)
)

if (length(missing_profile_cols) > 0) {
  stop(
    "Diagnostic-profile table missing columns:\n",
    paste(missing_profile_cols, collapse = ", ")
  )
}


required_ecr_cols <- c(
  "HydroID",
  "ECR_context"
)

missing_ecr_cols <- setdiff(
  required_ecr_cols,
  names(ecr)
)

if (length(missing_ecr_cols) > 0) {
  stop(
    "ECR assignment table missing columns:\n",
    paste(missing_ecr_cols, collapse = ", ")
  )
}


if (
  !identical(
    names(ecr),
    c("HydroID", "ECR_context")
  )
) {
  stop(
    "Public ECR input must contain exactly two columns in this order: ",
    "HydroID, ECR_context.\nObserved columns:\n",
    paste(names(ecr), collapse = ", ")
  )
}


sensitive_ecr_patterns <- c(
  "area",
  "overlap",
  "fraction",
  "share",
  "geometry",
  "geom",
  "shape",
  "xcoord",
  "ycoord",
  "longitude",
  "latitude",
  "dominant_ECR_function"
)

sensitive_ecr_fields <- names(ecr)[
  vapply(
    names(ecr),
    function(v) {
      any(
        stringr::str_detect(
          v,
          stringr::regex(
            sensitive_ecr_patterns,
            ignore_case = TRUE
          )
        )
      )
    },
    logical(1)
  )
]

if (length(sensitive_ecr_fields) > 0) {
  stop(
    "Sensitive ECR-derived fields were detected in the public input:\n",
    paste(sensitive_ecr_fields, collapse = ", ")
  )
}


# ============================================================
# 6. Fundamental QA
# ============================================================

if (nrow(profiles) != 187) {
  stop(
    "Expected 187 profile rows, found: ",
    nrow(profiles)
  )
}

if (n_distinct(profiles$HydroID) != 187) {
  stop(
    "Diagnostic-profile HydroID is not one-to-one."
  )
}

if (nrow(ecr) != 187) {
  stop(
    "Expected 187 ECR rows, found: ",
    nrow(ecr)
  )
}

if (n_distinct(ecr$HydroID) != 187) {
  stop(
    "ECR HydroID is not one-to-one."
  )
}


unknown_ecr <- setdiff(
  unique(ecr$ECR_context),
  ecr_levels
)

if (length(unknown_ecr) > 0) {
  stop(
    "Unexpected ECR contexts:\n",
    paste(unknown_ecr, collapse = ", ")
  )
}


unknown_profiles <- setdiff(
  unique(profiles$dominant_diagnostic_profile),
  profile_levels
)

if (length(unknown_profiles) > 0) {
  stop(
    "Unexpected diagnostic profiles:\n",
    paste(unknown_profiles, collapse = ", ")
  )
}


# ============================================================
# 7. ECR assignment QA
# ============================================================

ecr_count_qa <- ecr %>%
  mutate(
    ECR_context = factor(
      ECR_context,
      levels = ecr_levels
    )
  ) %>%
  count(
    ECR_context,
    .drop = FALSE,
    name = "observed_n"
  ) %>%
  mutate(
    expected_n = unname(
      expected_ecr_counts[
        as.character(ECR_context)
      ]
    ),
    match_expected = observed_n == expected_n
  )

readr::write_csv(
  ecr_count_qa,
  out_ecr_counts,
  na = ""
)

if (!all(ecr_count_qa$match_expected)) {
  stop(
    "ECR group counts do not match the audited 49/81/26/15/16 assignment."
  )
}


# ============================================================
# 8. Merge
# ============================================================

dat <- profiles %>%
  left_join(
    ecr %>%
      select(
        HydroID,
        ECR_context
      ),
    by = "HydroID"
  )


if (nrow(dat) != 187) {
  stop(
    "Merged ECR diagnostic table is not 187 rows."
  )
}

if (any(is.na(dat$ECR_context))) {
  stop(
    "At least one HydroID failed to receive an ECR context."
  )
}


dat <- dat %>%
  mutate(

    ECR_context = factor(
      ECR_context,
      levels = ecr_levels
    ),

    dominant_diagnostic_profile = factor(
      dominant_diagnostic_profile,
      levels = profile_levels
    )

  )


readr::write_csv(
  dat,
  out_merged,
  na = ""
)


# ============================================================
# 9. Helper functions
# ============================================================

safe_q <- function(x, p) {

  x <- x[is.finite(x)]

  if (length(x) == 0) {
    return(NA_real_)
  }

  as.numeric(
    quantile(
      x,
      probs = p,
      names = FALSE,
      na.rm = TRUE
    )
  )
}


group_summary <- function(df, variable) {

  var_sym <- rlang::sym(variable)

  df %>%
    group_by(ECR_context) %>%
    summarise(

      n_total = n(),

      n_valid = sum(
        is.finite(!!var_sym)
      ),

      mean = mean(
        !!var_sym,
        na.rm = TRUE
      ),

      sd = sd(
        !!var_sym,
        na.rm = TRUE
      ),

      median = median(
        !!var_sym,
        na.rm = TRUE
      ),

      q25 = safe_q(
        !!var_sym,
        0.25
      ),

      q75 = safe_q(
        !!var_sym,
        0.75
      ),

      min = min(
        !!var_sym,
        na.rm = TRUE
      ),

      max = max(
        !!var_sym,
        na.rm = TRUE
      ),

      .groups = "drop"
    )
}


kw_with_epsilon <- function(df, variable) {

  tmp <- df %>%
    select(
      ECR_context,
      all_of(variable)
    ) %>%
    rename(
      value = all_of(variable)
    ) %>%
    filter(
      is.finite(value),
      !is.na(ECR_context)
    )

  kw <- kruskal.test(
    value ~ ECR_context,
    data = tmp
  )

  n <- nrow(tmp)
  k <- n_distinct(tmp$ECR_context)

  epsilon_sq <- (
    as.numeric(kw$statistic) -
      k +
      1
  ) / (
    n -
      k
  )

  tibble::tibble(

    variable = variable,

    n = n,

    k_groups = k,

    H = as.numeric(
      kw$statistic
    ),

    df = as.numeric(
      kw$parameter
    ),

    p_value = kw$p.value,

    epsilon_squared = epsilon_sq

  )
}


pairwise_wilcox_holm <- function(
    df,
    variable,
    group_levels
) {

  tmp <- df %>%
    select(
      ECR_context,
      all_of(variable)
    ) %>%
    rename(
      value = all_of(variable)
    ) %>%
    filter(
      is.finite(value),
      !is.na(ECR_context)
    )

  combinations <- combn(
    group_levels,
    2,
    simplify = FALSE
  )

  result <- lapply(
    combinations,
    function(pair) {

      g1 <- pair[1]
      g2 <- pair[2]

      x <- tmp$value[
        tmp$ECR_context == g1
      ]

      y <- tmp$value[
        tmp$ECR_context == g2
      ]

      wt <- suppressWarnings(
        wilcox.test(
          x,
          y,
          exact = FALSE,
          paired = FALSE
        )
      )

      tibble::tibble(

        variable = variable,

        group1 = g1,

        group2 = g2,

        n1 = length(x),

        n2 = length(y),

        median1 = median(
          x,
          na.rm = TRUE
        ),

        median2 = median(
          y,
          na.rm = TRUE
        ),

        median_difference_group1_minus_group2 =
          median(
            x,
            na.rm = TRUE
          ) -
          median(
            y,
            na.rm = TRUE
          ),

        W = as.numeric(
          wt$statistic
        ),

        p_raw = wt$p.value

      )
    }
  ) %>%
    bind_rows()

  result %>%
    mutate(

      p_Holm = p.adjust(
        p_raw,
        method = "holm"
      ),

      significant_Holm_0_05 =
        p_Holm < 0.05

    ) %>%
    arrange(p_Holm)
}


# ============================================================
# 10. Dominant profile contingency table
# ============================================================

# Frozen manuscript inference:
# Undefined profiles are excluded from dominant-profile association analysis.
dat_defined <- dat %>%
  filter(
    dominant_diagnostic_profile != "Undefined"
  ) %>%
  droplevels()


profile_count_long <- dat_defined %>%
  count(
    ECR_context,
    dominant_diagnostic_profile,
    .drop = FALSE,
    name = "n"
  )


readr::write_csv(
  profile_count_long,
  out_profile_counts,
  na = ""
)


profile_percent <- profile_count_long %>%
  group_by(ECR_context) %>%
  mutate(
    group_total = sum(n),
    percent_within_ECR = 100 * n / group_total
  ) %>%
  ungroup()


readr::write_csv(
  profile_percent,
  out_profile_percent,
  na = ""
)


# Wide matrix for statistical test
profile_table <- table(
  dat_defined$ECR_context,
  dat_defined$dominant_diagnostic_profile
)


# ============================================================
# 11. Monte Carlo contingency-table test
# ============================================================

# Fixed seed for reproducibility
set.seed(20260915)

B_mc <- 9999

chi_mc <- chisq.test(
  profile_table,
  simulate.p.value = TRUE,
  B = B_mc
)

# Also calculate asymptotic result so df and standard chi-square
# quantities are explicitly retained.
chi_asym <- suppressWarnings(
  chisq.test(
    profile_table,
    simulate.p.value = FALSE,
    correct = FALSE
  )
)

n_profile <- sum(profile_table)

r_profile <- nrow(profile_table)
c_profile <- ncol(profile_table)

cramer_v <- sqrt(
  as.numeric(chi_asym$statistic) /
    (
      n_profile *
        min(
          r_profile - 1,
          c_profile - 1
        )
    )
)


profile_association <- tibble::tibble(

  analysis =
    "Dominant diagnostic profile by ECR functional context",

  Undefined_included = FALSE,

  n = n_profile,

  n_ECR_contexts = r_profile,

  n_profile_categories = c_profile,

  chi_square = as.numeric(
    chi_asym$statistic
  ),

  df_asymptotic = as.numeric(
    chi_asym$parameter
  ),

  p_asymptotic = chi_asym$p.value,

  Monte_Carlo_B = B_mc,

  p_Monte_Carlo = chi_mc$p.value,

  Cramers_V = cramer_v

)


readr::write_csv(
  profile_association,
  out_profile_test,
  na = ""
)


# ============================================================
# 12. Historical export alias. Both tests exclude Undefined and use the same seed.
# ============================================================

profile_table_defined <- table(
  dat_defined$ECR_context,
  dat_defined$dominant_diagnostic_profile
)


set.seed(20260915)

chi_mc_defined <- chisq.test(
  profile_table_defined,
  simulate.p.value = TRUE,
  B = B_mc
)

chi_asym_defined <- suppressWarnings(
  chisq.test(
    profile_table_defined,
    simulate.p.value = FALSE,
    correct = FALSE
  )
)

n_defined <- sum(
  profile_table_defined
)

r_defined <- nrow(
  profile_table_defined
)

c_defined <- ncol(
  profile_table_defined
)

cramer_v_defined <- sqrt(
  as.numeric(
    chi_asym_defined$statistic
  ) /
    (
      n_defined *
        min(
          r_defined - 1,
          c_defined - 1
        )
    )
)


profile_association_defined <- tibble::tibble(

  analysis =
    "Sensitivity excluding Undefined profiles",

  Undefined_included = FALSE,

  n = n_defined,

  n_ECR_contexts = r_defined,

  n_profile_categories = c_defined,

  chi_square = as.numeric(
    chi_asym_defined$statistic
  ),

  df_asymptotic = as.numeric(
    chi_asym_defined$parameter
  ),

  p_asymptotic =
    chi_asym_defined$p.value,

  Monte_Carlo_B = B_mc,

  p_Monte_Carlo =
    chi_mc_defined$p.value,

  Cramers_V =
    cramer_v_defined

)


readr::write_csv(
  profile_association_defined,
  out_profile_test_sens,
  na = ""
)


# ============================================================
# 13. Relative cross-boundary share
# ============================================================

# Frozen manuscript inference:
# Cross-boundary comparisons are restricted to genuine non-headwaters
# where upstream attribution is structurally defined.
dat_nonhead <- dat %>%
  filter(
    !is_headwater
  )


relative_summary <- group_summary(
  dat_nonhead,
  "cross_boundary_relative_share"
)


readr::write_csv(
  relative_summary,
  out_rel_summary,
  na = ""
)


relative_kw <- kw_with_epsilon(
  dat_nonhead,
  "cross_boundary_relative_share"
)


readr::write_csv(
  relative_kw,
  out_rel_kw,
  na = ""
)


relative_pairwise <- pairwise_wilcox_holm(
  dat_nonhead,
  "cross_boundary_relative_share",
  ecr_levels
)


readr::write_csv(
  relative_pairwise,
  out_rel_pairwise,
  na = ""
)


# ============================================================
# 14. Absolute cross-boundary negative attribution
# ============================================================

absolute_summary <- group_summary(
  dat_nonhead,
  "cross_boundary_negative"
)


readr::write_csv(
  absolute_summary,
  out_abs_summary,
  na = ""
)


absolute_kw <- kw_with_epsilon(
  dat_nonhead,
  "cross_boundary_negative"
)


readr::write_csv(
  absolute_kw,
  out_abs_kw,
  na = ""
)


absolute_pairwise <- pairwise_wilcox_holm(
  dat_nonhead,
  "cross_boundary_negative",
  ecr_levels
)


readr::write_csv(
  absolute_pairwise,
  out_abs_pairwise,
  na = ""
)


# ============================================================
# 15. Neighborhood/upstream composition
#     DESCRIPTIVE ONLY
# ============================================================

# Headwaters:
# upstream is structurally undefined.
#
# Therefore inferential comparison of upstream shares across
# all 187 subwatersheds is not appropriate.
#
# Main composition summary below is restricted to genuine
# non-headwaters where upstream context exists.


context_nonhead <- dat %>%
  filter(
    !is_headwater
  )


context_desc <- context_nonhead %>%
  group_by(ECR_context) %>%
  summarise(

    n_nonheadwaters = n(),

    n_with_cross_boundary_signal =
      sum(
        cross_boundary_negative > 1e-12,
        na.rm = TRUE
      ),

    median_neighborhood_share =
      median(
        neighborhood_share,
        na.rm = TRUE
      ),

    q25_neighborhood_share =
      safe_q(
        neighborhood_share,
        0.25
      ),

    q75_neighborhood_share =
      safe_q(
        neighborhood_share,
        0.75
      ),

    mean_neighborhood_share =
      mean(
        neighborhood_share,
        na.rm = TRUE
      ),

    median_upstream_share =
      median(
        upstream_share,
        na.rm = TRUE
      ),

    q25_upstream_share =
      safe_q(
        upstream_share,
        0.25
      ),

    q75_upstream_share =
      safe_q(
        upstream_share,
        0.75
      ),

    mean_upstream_share =
      mean(
        upstream_share,
        na.rm = TRUE
      ),

    n_upstream_share_gt_neighborhood_share =
      sum(
        upstream_share >
          neighborhood_share,
        na.rm = TRUE
      ),

    percent_upstream_share_gt_neighborhood_share =
      100 *
        n_upstream_share_gt_neighborhood_share /
        n_with_cross_boundary_signal,

    .groups = "drop"
  )


readr::write_csv(
  context_desc,
  out_context_desc,
  na = ""
)


# ============================================================
# 16. Final QA
# ============================================================

if (nrow(dat) != 187) {
  stop(
    "Merged analysis table does not contain 187 rows."
  )
}

if (nrow(dat_defined) != sum(as.character(dat$dominant_diagnostic_profile) != "Undefined")) {
  stop("Defined profiles do not match the current classified population.")
}

if (sum(profile_count_long$n) != nrow(dat_defined)) {
  stop(
    "Contingency-table counts do not sum to the defined-profile analysis population."
  )
}

if (sum(dat$is_headwater) != 97) {
  stop(
    "Expected 97 headwaters."
  )
}

if (sum(!dat$is_headwater) != 90) {
  stop(
    "Expected 90 genuine non-headwaters."
  )
}


# Headwater upstream must remain structurally undefined
if (
  any(
    !is.na(
      dat$upstream_share[
        dat$is_headwater
      ]
    )
  )
) {
  stop(
    "Headwater upstream share unexpectedly defined."
  )
}


# Relative share should only be NA when total negative
# attribution is undefined/zero.
n_relative_valid <- sum(
  is.finite(
    dat_nonhead$cross_boundary_relative_share
  )
)


final_qa <- tibble::tibble(

  check = c(

    "merged_rows",

    "unique_HydroID",

    "ECR_contexts",

    "ECR_counts_match_49_81_26_15_16",

    "headwaters",

    "genuine_nonheadwaters",

    "profile_categories",

    "profile_counts_sum",

    "Undefined_profiles",

    "relative_cross_boundary_valid_n",

    "absolute_cross_boundary_valid_n",

    "Monte_Carlo_B",

    "main_profile_Monte_Carlo_p",

    "main_profile_Cramers_V",

    "relative_KW_H",

    "relative_KW_p",

    "relative_epsilon_squared",

    "absolute_KW_H",

    "absolute_KW_p",

    "absolute_epsilon_squared",

    "headwater_upstream_interpreted",

    "ECR_used_in_EEQI_or_model_fitting",

    "ECR_public_input_columns",

    "restricted_ECR_geometry_read",

    "sensitive_ECR_fields_present",

    "ECR_public_input_deidentified"

  ),

  value = c(

    as.character(
      nrow(dat)
    ),

    as.character(
      n_distinct(dat$HydroID)
    ),

    as.character(
      n_distinct(dat$ECR_context)
    ),

    as.character(
      all(ecr_count_qa$match_expected)
    ),

    as.character(
      sum(dat$is_headwater)
    ),

    as.character(
      sum(!dat$is_headwater)
    ),

    as.character(
      n_distinct(
        dat_defined$dominant_diagnostic_profile
      )
    ),

    as.character(
      sum(profile_count_long$n)
    ),

    as.character(
      sum(
        dat$dominant_diagnostic_profile ==
          "Undefined"
      )
    ),

    as.character(
      n_relative_valid
    ),

    as.character(
      sum(
        is.finite(
          dat_nonhead$cross_boundary_negative
        )
      )
    ),

    as.character(
      B_mc
    ),

    format(
      profile_association$p_Monte_Carlo,
      scientific = TRUE,
      digits = 16
    ),

    format(
      profile_association$Cramers_V,
      digits = 16
    ),

    format(
      relative_kw$H,
      digits = 16
    ),

    format(
      relative_kw$p_value,
      scientific = TRUE,
      digits = 16
    ),

    format(
      relative_kw$epsilon_squared,
      digits = 16
    ),

    format(
      absolute_kw$H,
      digits = 16
    ),

    format(
      absolute_kw$p_value,
      scientific = TRUE,
      digits = 16
    ),

    format(
      absolute_kw$epsilon_squared,
      digits = 16
    ),

    "NO",

    "NO",

    paste(names(ecr), collapse = "|"),

    "NO",

    as.character(length(sensitive_ecr_fields) > 0),

    "YES"

  )
)


readr::write_csv(
  final_qa,
  out_final_qa,
  na = ""
)


# ============================================================
# 17. Console report
# ============================================================

cat("\n")
cat("====================================================\n")
cat("ECR FUNCTIONAL-CONTEXT COMPARISON COMPLETE\n")
cat("====================================================\n\n")


cat("ECR group counts:\n")
print(
  ecr_count_qa
)


cat("\nDominant diagnostic profiles by ECR context:\n")
print(
  profile_count_long
)


cat("\nProfile association:\n")
print(
  profile_association
)


cat("\nSensitivity excluding Undefined:\n")
print(
  profile_association_defined
)


cat("\nRelative cross-boundary share:\n")
print(
  relative_kw
)


cat("\nAbsolute cross-boundary negative attribution:\n")
print(
  absolute_kw
)


cat("\nNon-headwater neighborhood/upstream composition:\n")
print(
  context_desc
)


cat("\nKey headline results:\n")

cat(
  "Profile association: chi-square = ",
  round(
    profile_association$chi_square,
    6
  ),
  ", Monte Carlo P = ",
  format(
    profile_association$p_Monte_Carlo,
    scientific = TRUE
  ),
  ", Cramer's V = ",
  round(
    profile_association$Cramers_V,
    6
  ),
  "\n",
  sep = ""
)


cat(
  "Relative cross-boundary share: H = ",
  round(
    relative_kw$H,
    6
  ),
  ", P = ",
  format(
    relative_kw$p_value,
    scientific = TRUE
  ),
  ", epsilon^2 = ",
  round(
    relative_kw$epsilon_squared,
    6
  ),
  "\n",
  sep = ""
)


cat(
  "Absolute cross-boundary attribution: H = ",
  round(
    absolute_kw$H,
    6
  ),
  ", P = ",
  format(
    absolute_kw$p_value,
    scientific = TRUE
  ),
  ", epsilon^2 = ",
  round(
    absolute_kw$epsilon_squared,
    6
  ),
  "\n",
  sep = ""
)


cat("\nOutputs:\n")
cat(out_dir, "\n")


cat("\nECR_PROFILE_ASSOCIATION = PASS\n")
cat("RELATIVE_CROSS_BOUNDARY_COMPARISON = PASS\n")
cat("ABSOLUTE_CROSS_BOUNDARY_COMPARISON = PASS\n")
cat("HEADWATER_UPSTREAM_INTERPRETATION = EXCLUDED\n")
cat("ECR_ENTERED_MODEL_FITTING = NO\n")
cat("RESTRICTED_ECR_GEOMETRY_READ = NO\n")
cat("SENSITIVE_ECR_FIELDS_PRESENT = NO\n")
cat("ECR_PUBLIC_INPUT_DEIDENTIFIED = PASS\n")
cat("READY_FOR_ECR_RESULT_INTERPRETATION = YES\n")

cat("====================================================\n")
