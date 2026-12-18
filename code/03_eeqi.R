# Stage 2: seven module scores to the integrated EEQI.
# Use the shared min-max range for the four landscape module scores
# and individual ranges for the three process module scores.
# PC1 is oriented toward better ecological conditions using Pro_EcoS and Pro_EnvS.
# The external reference datasets are used for validation only.
rm(list = ls())

#----------------------------------------------------------------------
# 0. Packages
#----------------------------------------------------------------------
source(file.path(Sys.getenv("EEQI_ROOT"), "code", "paths.R"), encoding = "UTF-8")
pkgs <- c("dplyr","readr","ggplot2","ggrepel","grid","scales")
to_install <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
if (length(to_install)) stop("Install missing R packages: ",paste(to_install,collapse=", "))
invisible(lapply(pkgs, library, character.only = TRUE))


library(ggnewscale)



# -----------------------------
# Unified style (Part0)
# -----------------------------
script_dir <- file.path(root, "code")
style_file <- file.path(script_dir, "Part0_EEQI_common_style.R")
if (file.exists(style_file)) {
  source(style_file, encoding = "UTF-8")
  message("Loaded unified style: ", style_file)
} else {
  message("Part0_EEQI_common_style.R was not found. Using script defaults.")
}

save_plots <- identical(Sys.getenv("EEQI_PLOTS"), "1")
dpi_png <- 600

#----------------------------------------------------------------------
# 1. Paths: use recovered Stage-1 output and current project result folders
#----------------------------------------------------------------------
base_in_dir <- work
base_out_dir <- file.path(work, "04_EEQI_FINAL")

# Part1 revised output
in_dir   <- file.path(base_in_dir, "03_STAGE1_MODULES", "index_scores")
infile   <- file.path(in_dir, "HydroID_scores_all_modules.csv")

# Read only the two plotting attributes extracted from the watershed DBF.
label_path <- file.path(root, "data", "01_SOURCE_DATA", "subbasin_labels.csv")

out_dir <- base_out_dir
if(!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# outputs (min_max only)
out_full      <- file.path(out_dir, "EEQI_min_max_full.csv")
out_byHydroID <- file.path(out_dir, "EEQI_min_max_byHydroID.csv")
out_pca_table <- file.path(out_dir, "EEQI_min_max_PCA_table.csv")
out_loadings  <- file.path(out_dir, "EEQI_min_max_loadings_PC1_PC2.csv")
out_sign_lock <- file.path(out_dir, "EEQI_min_max_direction_lock_QA.csv")
out_fig_png   <- file.path(out_dir, "Fig_PCA_biplot_EEQI_min_max.png")
out_fig_pdf   <- file.path(out_dir, "Fig_PCA_biplot_EEQI_min_max.pdf")


#----------------------------------------------------------------------
# 2. Helpers
#----------------------------------------------------------------------
stop_if_missing <- function(p){
  if(!file.exists(p)) stop(paste0("File not found: ", p))
}

to_numeric_clean <- function(x){
  if(is.numeric(x)) return(x)
  x <- as.character(x)
  x <- trimws(x)
  x[x %in% c("", "NA","NaN","null","NULL","NoData","NODATA","nodata")] <- NA
  x <- gsub(",", "", x, fixed = TRUE)
  suppressWarnings(as.numeric(x))
}

# positive min-max using provided range (global or per-column)
minmax_pos_with_range <- function(x, r){
  if(length(r) != 2 || !is.finite(r[1]) || !is.finite(r[2]) || diff(r) == 0){
    return(rep(NA_real_, length(x)))
  }
  (x - r[1]) / diff(r)
}

# per-column positive min-max
minmax_pos <- function(x){
  r <- range(x, na.rm = TRUE)
  if(!is.finite(r[1]) || !is.finite(r[2]) || diff(r) == 0) return(rep(NA_real_, length(x)))
  (x - r[1]) / diff(r)
}

# Try to attach subbasin column if missing (keep old style logic)
attach_subbasin <- function(df, path){
  labels <- readr::read_csv(path, show_col_types=FALSE)
  stopifnot(nrow(labels)==187L, !anyDuplicated(labels$HydroID), setequal(df$HydroID, labels$HydroID))
  dplyr::left_join(df, labels, by="HydroID")
}

# Biplot (KEEP OLD STYLE: 0-axis crosshair + polygon fill ellipse + dashed boundary)
plot_biplot_final <- function(site, load, var_exp, subbasin_colors, type_colors, title_stub=NULL){

  arrow_scale <- 0.85 * min(
    diff(range(site$PC1, na.rm = TRUE)),
    diff(range(site$PC2, na.rm = TRUE))
  )
  load2 <- load
  load2$PC1 <- load2$PC1 * arrow_scale
  load2$PC2 <- load2$PC2 * arrow_scale

  pc1_lab <- paste0("PCA1 (", round(100 * var_exp[1], 1), "%)")
  pc2_lab <- paste0("PCA2 (", round(100 * var_exp[2], 1), "%)")

  # --- Base: keep classic + crosshair exactly as old script ---
  p <- ggplot(site, aes(PC1, PC2)) +
    geom_hline(yintercept = 0, linewidth = 1.0, color = "black") +
    geom_vline(xintercept = 0, linewidth = 1.0, color = "black")

  # ----- Subbasin layer (optional) -----
  if("subbasin" %in% names(site)){
    site$subbasin <- trimws(as.character(site$subbasin))
    ok_sub <- names(subbasin_colors)

    if(length(site$subbasin) > 0 && all(unique(site$subbasin) %in% ok_sub)){
      site$subbasin <- factor(site$subbasin, levels = ok_sub)

      p <- p +
        stat_ellipse(aes(fill = subbasin),
                     type = "norm", level = 0.95,
                     geom = "polygon", alpha = 0.18, color = NA) +
        stat_ellipse(aes(color = subbasin),
                     type = "norm", level = 0.95,
                     linewidth = 0.9, linetype = "dashed") +
        geom_point(aes(color = subbasin), size = 2.1, alpha = 0.88) +
        scale_color_manual(name = "Subbasin", values = subbasin_colors) +
        scale_fill_manual(name = "Subbasin", values = subbasin_colors) +
        ggnewscale::new_scale_color()

    } else {
      message("Note: subbasin not matching expected categories; biplot uses grey points only.")
      p <- p + geom_point(size = 2.1, alpha = 0.88, color = "grey20") +
        ggnewscale::new_scale_color()
    }

  } else {
    p <- p + geom_point(size = 2.1, alpha = 0.88, color = "grey20") +
      ggnewscale::new_scale_color()
  }

  # ----- Arrows (indicator types) -----
  p <- p +
    geom_segment(
      data = load2,
      aes(x = 0, y = 0, xend = PC1, yend = PC2, color = Type),
      arrow = arrow(length = grid::unit(0.25, "cm")),
      linewidth = 1.15,
      inherit.aes = FALSE
    ) +
    geom_text_repel(
      data = load2,
      aes(x = PC1, y = PC2, label = metric, color = Type),
      size = 4.2,
      show.legend = FALSE,
      max.overlaps = Inf,
      inherit.aes = FALSE
    ) +
    scale_color_manual(name = "Indicator type", values = type_colors) +
    labs(x = pc1_lab, y = pc2_lab, title = title_stub) +
    theme_classic(base_size = 14) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5),
      axis.title = element_text(face = "bold"),
      axis.text  = element_text(color = "black"),
      legend.title = element_text(face = "bold"),
      legend.position = "right",
      legend.box = "vertical",
      legend.spacing.y = grid::unit(0.6, "cm")
    )

  p
}

#----------------------------------------------------------------------
# 3. Read integrated module score table (from Part1 merge)
#----------------------------------------------------------------------
stop_if_missing(infile)
df <- readr::read_csv(infile, show_col_types = FALSE)
names(df) <- make.unique(names(df), sep = ".")

# Group labels only affect the biplot and the annotated table.
df <- attach_subbasin(df, label_path)

# Expected final vars (explicit order for reproducibility)
vars_expected <- c("Pat_ESS","Pat_LSS","Pat_PSS","Pat_LanS","Pro_SES","Pro_EcoS","Pro_EnvS")
vars_final <- vars_expected[vars_expected %in% names(df)]
miss <- setdiff(vars_expected, vars_final)
if(length(miss) > 0){
  stop("Missing required columns in Part1 output: ", paste(miss, collapse = ", "))
}

# Numeric coercion
df[vars_final] <- lapply(df[vars_final], to_numeric_clean)

X <- df[, vars_final, drop = FALSE]
keep <- complete.cases(X)
Xc_raw <- X[keep, , drop = FALSE]

if(nrow(Xc_raw) < 3){
  stop("用于 PCA 的有效单元数量不足（<3）。请检查缺失值或 Part1 合并是否成功。")
}

cat("Valid rows for EEQI PCA:", sum(keep), " / ", nrow(df), "\n")
cat("Variables used:", paste(vars_final, collapse = ", "), "\n\n")

#----------------------------------------------------------------------
# 4. Compute EEQI_min_max ONLY  ✅ Pat_* min-max global range + PC1 score
#----------------------------------------------------------------------
# Colors and type map (KEEP OLD STYLE)
subbasin_colors <- eeqi_pal_subbasin

type_colors <- eeqi_pal_part2_type

indicator_type_map_final <- data.frame(
  metric = vars_final,
  Type = ifelse(grepl("^Pat_", vars_final), "Landscape pattern", "Process"),
  stringsAsFactors = FALSE
)
indicator_type_map_final$Type <- factor(indicator_type_map_final$Type,
                                        levels = c("Landscape pattern","Process"))

# ---- Precompute Pat_* global range on VALID rows only (keep) ----
pat_cols <- c("Pat_ESS","Pat_LSS","Pat_PSS","Pat_LanS")
pat_cols <- pat_cols[pat_cols %in% vars_final]
if(length(pat_cols) != 4){
  stop("Pat_* columns incomplete. Found: ", paste(pat_cols, collapse = ", "))
}
pat_global_range <- range(unlist(Xc_raw[, pat_cols, drop=FALSE]), na.rm = TRUE)
cat("Pat_* global min/max (used for EEQI_min_max): ",
    pat_global_range[1], " ~ ", pat_global_range[2], "\n\n")

# ---- Build analysis matrix: min-max (Pat_* global range; Pro_* per-column) ----
Xc <- X[keep, , drop = FALSE]
Xc2 <- Xc

# Pat_* global min-max
for(pc in pat_cols){
  Xc2[[pc]] <- minmax_pos_with_range(Xc[[pc]], pat_global_range)
}

# Pro_* per-column min-max
other_cols <- setdiff(vars_final, pat_cols)
for(oc in other_cols){
  Xc2[[oc]] <- minmax_pos(Xc[[oc]])
}

Xc2 <- as.data.frame(Xc2)

# ---- PCA settings (as min-max variant in old script): center=TRUE, scale.=FALSE ----
pca <- prcomp(Xc2, center = TRUE, scale. = FALSE)
eig <- pca$sdev^2
var_exp <- eig / sum(eig)
cum_var <- cumsum(var_exp)

# ---- Deterministic PC1 orientation lock using internal formal modules only ----
eco_env_cols <- c("Pro_EcoS", "Pro_EnvS")
if(!all(eco_env_cols %in% names(Xc2))){
  stop("Missing internal EEQ sign-lock anchors: ",
       paste(setdiff(eco_env_cols, names(Xc2)), collapse = ", "))
}

eco_env_standardized <- scale(
  as.matrix(Xc2[, eco_env_cols, drop = FALSE]),
  center = TRUE,
  scale = TRUE
)
eco_env_anchor <- rowMeans(eco_env_standardized, na.rm = FALSE)
eeq_pc1_pre_lock <- as.numeric(pca$x[, 1])
pre_lock_rho <- suppressWarnings(cor(
  eeq_pc1_pre_lock,
  eco_env_anchor,
  method = "spearman",
  use = "complete.obs"
))
if(!is.finite(pre_lock_rho)) stop("EEQ sign lock correlation is not finite.")

sign_flipped <- pre_lock_rho < 0
if(sign_flipped){
  pca$x[, 1] <- -pca$x[, 1]
  pca$rotation[, 1] <- -pca$rotation[, 1]
}

post_lock_rho <- suppressWarnings(cor(
  as.numeric(pca$x[, 1]),
  eco_env_anchor,
  method = "spearman",
  use = "complete.obs"
))
if(!is.finite(post_lock_rho) || post_lock_rho < 0){
  stop("EEQ sign lock failed: higher EEQ must represent better ecological/environmental conditions.")
}

direction_lock_qa <- data.frame(
  score = "EEQI_min_max",
  anchor = "mean of standardized Pro_EcoS and Pro_EnvS",
  external_reference_used_for_sign = FALSE,
  required_relationship = "non-negative Spearman correlation",
  pre_lock_spearman_rho = pre_lock_rho,
  sign_flipped = sign_flipped,
  post_lock_spearman_rho = post_lock_rho,
  stringsAsFactors = FALSE
)
readr::write_csv(direction_lock_qa, out_sign_lock, na = "")
cat(
  "EEQ sign lock: pre rho =", pre_lock_rho,
  "; flipped =", sign_flipped,
  "; post rho =", post_lock_rho, "\n"
)

# PC1 remains governed by the ecological/environmental anchor.
# Align PC2 for reproducible biplots only, and check PC1 against frozen orientation.
ref2 <- read.csv(file.path(auth, "PCA_frozen_orientation_reference.csv"))
ref2 <- ref2[ref2$stage == "Stage2", , drop = FALSE]
stopifnot(setequal(unique(ref2$PC), 1:2),
          !anyDuplicated(ref2[c("indicator", "PC")]),
          nrow(ref2) == 2 * nrow(pca$rotation))
dots2 <- vapply(1:2, function(j) {
  rr <- ref2[ref2$PC == j, , drop = FALSE]
  stopifnot(setequal(rr$indicator, rownames(pca$rotation)))
  vv <- rr$reference_loading[match(rownames(pca$rotation), rr$indicator)]
  stopifnot(all(is.finite(vv)), abs(sum(vv^2) - 1) < 1e-8)
  sum(vv * pca$rotation[, j])
}, numeric(1))
stopifnot(dots2[1] > 0.999999, abs(dots2[2]) > 0.999999)
pca$x[,2] <- pca$x[,2] * sign(dots2[2])
pca$rotation[,2] <- pca$rotation[,2] * sign(dots2[2])
write.csv(data.frame(component=c("PC1", "PC2"), prealignment_dot=dots2,
                     multiplier=c(1, sign(dots2[2])),
                     variance_fraction=var_exp[1:2]),
          file.path(out_dir, "EEQI_R11_PC_orientation_QA.csv"), row.names=FALSE)

# ==============================
# 核心修改：综合得分 = PC1 得分
# （不再使用累计贡献率>=80%的多PC加权）
# ==============================
df$EEQI_min_max <- NA_real_
df$EEQI_min_max[keep] <- as.numeric(pca$x[, 1])

#----------------------------------------------------------------------
# 5. Export (min_max only + compatibility file)
#----------------------------------------------------------------------
# full table with EEQI_min_max
readr::write_csv(df, out_full, na = "")

# by HydroID
readr::write_csv(df[keep, c("HydroID", "EEQI_min_max")],
                 out_byHydroID, na = "")

# PCA table
pca_table <- data.frame(
  PC = paste0("PC", seq_along(eig)),
  Eigenvalue = eig,
  Variance = var_exp,
  CumVariance = cum_var
)
readr::write_csv(pca_table, out_pca_table, na = "")

# loadings
load_df <- data.frame(metric = rownames(pca$rotation),
                      pca$rotation[, 1:2, drop = FALSE])
readr::write_csv(load_df, out_loadings, na = "")

cat("\nSaved:\n",
    out_full, "\n",
    out_byHydroID, "\n",
    out_pca_table, "\n",
    out_loadings, "\n")

#----------------------------------------------------------------------
# 6. Biplot (KEEP OLD STYLE)  ----
#----------------------------------------------------------------------
if(ncol(pca$x) >= 2){

  site <- data.frame(PC1 = pca$x[,1], PC2 = pca$x[,2])
  if("subbasin" %in% names(df)) site$subbasin <- df$subbasin[keep]

  load <- as.data.frame(pca$rotation[, 1:2, drop = FALSE])
  load$metric <- rownames(load)
  load <- dplyr::left_join(load, indicator_type_map_final, by = "metric")

  p_biplot <- plot_biplot_final(
    site = site,
    load = load,
    var_exp = var_exp,
    subbasin_colors = subbasin_colors,
    type_colors = type_colors,
    title_stub = "EEQI PCA biplot (min_max)"
  )

  if (save_plots) ggsave(out_fig_png, p_biplot, width = 9.5, height = 8.5, dpi = dpi_png)
  if (save_plots) ggsave(out_fig_pdf, p_biplot, width = 9.5, height = 8.5)

  if (save_plots) cat("\nSaved biplot:\n", out_fig_png, "\n")
}

#======================================================================
# END (Part 2)
#======================================================================
