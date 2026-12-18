# Stage 1: processed indicators to seven module scores.
# The retained principal components are aligned to the versioned loading directions.
# Higher Pro_SES scores represent lower socioeconomic activity intensity.
#======================================================================
# Stage-1 PCA and module-score estimation
# Works for 4 modules:
#  A) Landscape pattern (Level groups) + metric-type linetype biplot
#  B) Ecological process (subbasin groups) + ggnewscale arrows
#  C) Socio-economic process (subbasin groups) + ggnewscale arrows
#  D) Environmental process (subbasin groups) + ggnewscale arrows
#
# Common steps:
# 1) Read + robust numeric clean
# 2) Raw distribution plots: hist+density, QQ -> PDF+PNG
# 3) log(x+1) transform selected vars
# 4) Direction-aware Min–Max normalization (Xu Hanqiu / RSEI style)
# 5) Z-score standardization
# 6) PCA on standardized vars -> weighted composite score (by var exp)
# 7) Biplot (template styles)
# 8) Export final score table
# 9) Merge EEQI module scores by HydroID (Pat_* + Pro_*)
#
# Notes:
# - Analysis-ready inputs are read from data/02_PROCESSED_INDICATORS
# - Stage-1 outputs are written under the run directory in 03_STAGE1_MODULES
# - Removed duplicate rm(list=ls()) to keep functions in memory
# - Merge step reuses existing helpers (no redefinition)
# - Final merged columns:
#   HydroID, Pat_ESS, Pat_LSS, Pat_PSS, Pat_LanS, Pro_SES, Pro_EcoS, Pro_EnvS
#======================================================================


#======================================================================
# 0. Packages + global helpers
#======================================================================
rm(list = ls())
source(file.path(Sys.getenv("EEQI_ROOT"), "code", "paths.R"), encoding = "UTF-8")
pkgs <- c("dplyr","tidyr","ggplot2","ggrepel","grid","readr")
to_install <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
if (length(to_install)) stop("Install missing R packages: ",paste(to_install,collapse=", "))
invisible(lapply(pkgs, library, character.only = TRUE))

# For biplots that require two color scales (points vs arrows)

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

#---------------------------
# Robust numeric cleaning
#---------------------------
to_numeric_clean <- function(x){
  if(is.numeric(x)) return(x)
  x <- as.character(x)
  x <- trimws(x)
  x[x %in% c("", "NA","NaN","null","NULL","NoData","NODATA","nodata")] <- NA
  x <- gsub(",", "", x, fixed = TRUE)
  suppressWarnings(as.numeric(x))
}

#---------------------------
# Save ggplot to PDF + PNG
#---------------------------
save_pdf_png <- function(stub, p, w, h, dpi_png = 600){
  if (save_plots) ggsave(paste0(stub, ".pdf"), p, width = w, height = h)
  if (save_plots) ggsave(paste0(stub, ".png"), p, width = w, height = h, dpi = dpi_png)
}

#---------------------------
# Direction-aware Min-Max (Xu Hanqiu / RSEI)
# direction: +1 positive (bigger better), -1 negative (bigger worse)
#---------------------------
minmax_xuhq <- function(x, direction = 1){
  r <- range(x, na.rm = TRUE)
  if(!is.finite(r[1]) || !is.finite(r[2]) || diff(r) == 0){
    return(rep(NA_real_, length(x)))
  }
  if(direction > 0) (x - r[1]) / diff(r) else (r[2] - x) / diff(r)
}

#---------------------------
# Z-score standardization
#---------------------------
zscore <- function(x){
  if(all(is.na(x)) || sd(x, na.rm = TRUE) == 0) return(rep(NA_real_, length(x)))
  as.numeric(scale(x))
}

#---------------------------
# PCA score (weighted by explained variance, first k PCs reach thr)
# Returns: list(pca=, keep=, var_exp=, scores=, k=, weights=, comp=)
#---------------------------
pca_weighted_score <- function(df, vars, thr = 0.80){
  X <- df[, vars, drop = FALSE]
  keep <- complete.cases(X)
  Xc <- X[keep, , drop = FALSE]
  pca <- prcomp(Xc, center = TRUE, scale. = FALSE)

  eig <- pca$sdev^2
  var_exp <- eig / sum(eig)
  cum_var <- cumsum(var_exp)

  k <- which(cum_var >= thr)[1]
  scores <- as.data.frame(pca$x)

  weights <- var_exp[1:k] / sum(var_exp[1:k])
  comp <- as.numeric(as.matrix(scores[, 1:k, drop = FALSE]) %*% weights)

  list(pca=pca, keep=keep, var_exp=var_exp, scores=scores, k=k, weights=weights, comp=comp)
}

# Align retained PCs with the versioned final loading orientation.
# This changes only arbitrary signs, never eigenvalues, retained PCs or weights.
# Stage 1 ecology retains its original historical reference alignment as well.
lock_retained_pc_orientation <- function(res, module) {
  file <- file.path(auth, "PCA_frozen_orientation_reference.csv")
  ref <- read.csv(file, stringsAsFactors = FALSE)
  ref <- ref[ref$stage == module, , drop = FALSE]
  axes <- seq_len(res$k)
  stopifnot(setequal(unique(ref$PC), axes),
            !anyDuplicated(ref[c("indicator", "PC")]),
            nrow(ref) == length(rownames(res$pca$rotation)) * res$k)
  names_pc <- paste0("PC", axes)
  dots <- numeric(res$k)
  for (j in axes) {
    rr <- ref[ref$PC == j, , drop = FALSE]
    stopifnot(setequal(rr$indicator, rownames(res$pca$rotation)))
    target <- rr$reference_loading[match(rownames(res$pca$rotation), rr$indicator)]
    stopifnot(all(is.finite(target)), abs(sum(target^2) - 1) < 1e-8)
    dots[j] <- sum(target * res$pca$rotation[, j])
  }
  # This contract is for the frozen input/version, not changed/new watersheds.
  stopifnot(all(is.finite(dots)), all(abs(dots) > 0.999999))
  multiplier <- sign(dots)
  res$pca$rotation[, axes] <- sweep(res$pca$rotation[, axes, drop = FALSE], 2, multiplier, "*")
  res$pca$x[, axes] <- sweep(res$pca$x[, axes, drop = FALSE], 2, multiplier, "*")
  res$scores <- as.data.frame(res$pca$x)
  res$comp <- as.numeric(as.matrix(res$scores[, axes, drop = FALSE]) %*% res$weights)
  write.csv(data.frame(component = names_pc, prealignment_dot = dots,
                       multiplier = multiplier, variance_fraction = res$var_exp[axes],
                       weight = res$weights),
            paste0(module, "_R11_retained_PC_orientation_QA.csv"), row.names = FALSE)
  res
}

#---------------------------
# Long table helper (fixed facet order)
# type_map must have columns: metric, Type
#---------------------------
make_long <- function(df, vars, type_map, metric_order){
  df %>%
    dplyr::select(dplyr::all_of(vars)) %>%
    tidyr::pivot_longer(cols = dplyr::everything(),
                        names_to = "metric",
                        values_to = "value") %>%
    dplyr::left_join(type_map, by = "metric") %>%
    dplyr::mutate(metric = factor(metric, levels = metric_order))
}

#---------------------------
# File helpers (for merge + robustness)
#---------------------------
stop_if_missing <- function(p){
  if(!file.exists(p)) stop(paste0("File not found: ", p))
}
read_csv_safely <- function(p){
  stop_if_missing(p)
  readr::read_csv(p, show_col_types = FALSE, progress = FALSE)
}
must_have_cols <- function(df, cols, dfname="data"){
  miss <- cols[!cols %in% names(df)]
  if(length(miss) > 0) stop(paste0(dfname, " is missing columns: ", paste(miss, collapse=", ")))
}
pick_score_col <- function(df, candidates){
  hit <- candidates[candidates %in% names(df)]
  if(length(hit) == 0) stop(paste0("Cannot find score column. Tried: ", paste(candidates, collapse=", ")))
  hit[1]
}


#======================================================================
# 1) MODULE A: Landscape pattern (with Level)
#======================================================================
run_landscape_pattern <- function(
  workdir,
  infile = "landscape_all.csv",
  vars_all = c("AI","ED","IJI","LPI","LSI","MESH","PD","SPLIT"),
  log_vars = c("LPI","LSI","MESH","SPLIT","PD"),
  level_col = "Level",
  id_col = "HydroID",
  pca_thr = 0.80,
  w_fig = 10, h_fig = 6,
  out_prefix = "landscape"
){
  if(!dir.exists(workdir)) dir.create(workdir, recursive = TRUE)
  setwd(workdir)

  # ---- Metric type map (for legend + linetype in biplot)
  metric_type_map <- data.frame(
    metric = vars_all,
    Type = c("Aggregation metrics","Edge metrics","Division metrics","Area metrics",
             "Shape metrics","Connectivity metrics","Division metrics","Division metrics"),
    stringsAsFactors = FALSE
  )
  type_levels <- c("Area metrics","Edge metrics","Shape metrics",
                   "Connectivity metrics","Division metrics","Aggregation metrics")
  metric_type_map$Type <- factor(metric_type_map$Type, levels = type_levels)

  # Unified palette from Part0
  type_colors <- eeqi_pal_landscape_metric

  # ---- Read
  df_raw <- read.csv(infile, header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)

  miss <- vars_all[!vars_all %in% names(df_raw)]
  if(length(miss) > 0) stop(paste("缺少这些列：", paste(miss, collapse = ", ")))

  if(!level_col %in% names(df_raw)){
    message("提示：未找到分组列 ", level_col, "。后续PCA图将退化为 All space。")
  }

  # ---- Clean numeric
  df_raw[vars_all] <- lapply(df_raw[vars_all], to_numeric_clean)
  vars_use <- intersect(vars_all, names(df_raw))
  if(length(vars_use) < 2) stop("可用于分析的指标列少于2个，请检查数据。")

  # ---- Plots: raw hist+density + QQ
  plot_hist_density <- function(df_long){
    ggplot(df_long, aes(x = value)) +
      geom_histogram(aes(y = after_stat(density), fill = Type),
                     bins = 30, color = "grey30", alpha = 0.75) +
      geom_density(color = "grey30", linewidth = 0.9, na.rm = TRUE) +
      facet_wrap(~ metric, scales = "free", ncol = 4) +
      scale_fill_manual(values = type_colors) +
      theme_bw(base_size = 11) +
      theme(strip.background = element_rect(fill = "white", color = "grey50"),
            strip.text = element_text(face = "bold"),
            panel.grid = element_blank(),
            legend.position = "bottom") +
      labs(x = NULL, y = "Density", fill = "Metric type")
  }
  plot_qq <- function(df_long){
    ggplot(df_long, aes(sample = value)) +
      stat_qq(aes(color = Type), size = 0.9, alpha = 0.85, na.rm = TRUE) +
      stat_qq_line(color = "grey30", linewidth = 0.9, na.rm = TRUE) +
      facet_wrap(~ metric, scales = "free", ncol = 4) +
      scale_color_manual(values = type_colors) +
      theme_bw(base_size = 11) +
      theme(strip.background = element_rect(fill = "white", color = "grey50"),
            strip.text = element_text(face = "bold"),
            panel.grid = element_blank(),
            legend.position = "bottom") +
      labs(x = "Theoretical Quantiles", y = "Sample Quantiles", color = "Metric type")
  }

  df_long_raw <- make_long(df_raw, vars_use, metric_type_map, vars_all)
  save_pdf_png(paste0("Fig_hist_density_raw_", out_prefix), plot_hist_density(df_long_raw), w_fig, h_fig, dpi_png)
  save_pdf_png(paste0("Fig_qq_raw_", out_prefix), plot_qq(df_long_raw), w_fig, h_fig, dpi_png)

  # ---- log transform
  log_vars_use <- intersect(log_vars, vars_use)
  df_log <- df_raw
  if(length(log_vars_use) > 0){
    df_log[log_vars_use] <- lapply(df_log[log_vars_use], function(x) log(x + 1))
  }
  write.csv(df_log, paste0(out_prefix, "_log_mixed.csv"), row.names = FALSE)

  df_long_log <- make_long(df_log, vars_use, metric_type_map, vars_all)
  save_pdf_png(paste0("Fig_hist_density_log_", out_prefix), plot_hist_density(df_long_log), w_fig, h_fig, dpi_png)
  save_pdf_png(paste0("Fig_qq_log_", out_prefix), plot_qq(df_long_log), w_fig, h_fig, dpi_png)

  # ---- Direction Min-Max (Xu Hanqiu / RSEI style)
  dir <- c(AI=1, ED=-1, IJI=1, LPI=1, LSI=-1, MESH=1, PD=-1, SPLIT=-1)
  vars_norm <- intersect(names(dir), vars_use)
  if(length(vars_norm) < 2) stop("可用于方向标准化的指标少于2个，请检查列名是否一致。")

  df_mm <- df_log
  for(v in vars_norm){
    df_mm[[v]] <- minmax_xuhq(df_log[[v]], dir[[v]])
  }
  write.csv(df_mm, paste0(out_prefix, "_minmax_direction_xuhanqiu.csv"), row.names = FALSE)

  # ---- Z-score
  df_z <- df_mm
  df_z[vars_norm] <- lapply(df_mm[vars_norm], zscore)
  write.csv(df_z, paste0(out_prefix, "_minmax_direction_zscore.csv"), row.names = FALSE)

  # ---- PCA + composite score
  pca_res <- pca_weighted_score(df_z, vars_norm, thr = pca_thr)
  pca_res <- lock_retained_pc_orientation(pca_res, "landscape")
  cat("Landscape: Using first", pca_res$k, "PCs (cum var >= ", pca_thr, ")\n")

  df_z$LandscapeScore_PCA <- NA_real_
  df_z$LandscapeScore_PCA[pca_res$keep] <- pca_res$comp
  write.csv(df_z, paste0(out_prefix, "_standardized_with_PCA_score.csv"), row.names = FALSE)

  # ---- PCA biplot (template style, color = Level, linetype = metric Type)
  if(!level_col %in% names(df_z)) stop(paste0("找不到分组列：", level_col))

  site <- data.frame(
    PC1 = pca_res$scores$PC1,
    PC2 = pca_res$scores$PC2,
    Level = as.character(df_z[[level_col]][pca_res$keep])
  )

  # legend labels in English (only for plot)
  site$Level_plot <- dplyr::recode(
    site$Level,
    "PS" = "Production space",
    "ES" = "Ecological space",
    "LS" = "Living space",
    "landscape" = "Landscape",
    .default = site$Level
  )
  site$Level_plot <- factor(site$Level_plot,
                            levels = c("Ecological space","Production space","Living space","Landscape"))

  load <- as.data.frame(pca_res$pca$rotation[, 1:2])
  load$metric <- rownames(load)
  load <- load %>% left_join(metric_type_map, by="metric") %>% filter(metric %in% vars_norm)

  arrow_scale <- 0.75 * min(diff(range(site$PC1, na.rm=TRUE)),
                            diff(range(site$PC2, na.rm=TRUE)))
  load$PC1 <- load$PC1 * arrow_scale
  load$PC2 <- load$PC2 * arrow_scale

  pc1_lab <- paste0("PCA1 (", round(100 * pca_res$var_exp[1], 1), "%)")
  pc2_lab <- paste0("PCA2 (", round(100 * pca_res$var_exp[2], 1), "%)")

  level_colors <- eeqi_pal_level

  type_linetypes <- c(
    "Area metrics"         = "solid",
    "Edge metrics"         = "longdash",
    "Shape metrics"        = "dotted",
    "Connectivity metrics" = "dotdash",
    "Division metrics"     = "twodash",
    "Aggregation metrics"  = "dashed"
  )

  centers <- site %>%
    group_by(Level_plot) %>%
    summarise(cx = mean(PC1, na.rm=TRUE), cy = mean(PC2, na.rm=TRUE), .groups="drop")

  p_biplot <- ggplot(site, aes(PC1, PC2)) +
    geom_hline(yintercept=0, linewidth=1.0, color="black") +
    geom_vline(xintercept=0, linewidth=1.0, color="black") +
    geom_point(aes(color=Level_plot), size=2.2, alpha=0.70) +
    stat_ellipse(aes(color=Level_plot, fill=Level_plot),
                 type="norm", level=0.95,
                 geom="polygon", linewidth=0.9, linetype=2, alpha=0.15,
                 show.legend=FALSE) +
    geom_segment(data=load,
                 aes(x=0,y=0,xend=PC1,yend=PC2, linetype=Type),
                 arrow=arrow(length=grid::unit(0.22,"cm")),
                 linewidth=0.95, color="black") +
    geom_text_repel(data=load,
                    aes(PC1,PC2,label=metric),
                    size=4, color="black",
                    box.padding=0.25, point.padding=0.2,
                    max.overlaps=Inf) +
    geom_label(data=centers,
               aes(cx, cy, label=Level_plot, fill=Level_plot),
               color="white", label.size=0, size=4,
               fontface="bold", alpha=0.95, show.legend=FALSE) +
    scale_color_manual(values=level_colors, name="Landscape patterns") +
    scale_fill_manual(values=level_colors) +
    scale_linetype_manual(values=type_linetypes, name="Landscape metrics") +
    labs(x=pc1_lab, y=pc2_lab) +
    theme_classic(base_size=13) +
    theme(axis.title=element_text(face="bold"),
          axis.text=element_text(color="black"),
          legend.position="right",
          legend.title=element_text(face="bold"))

  if (save_plots) ggsave(paste0("Fig_PCA_biplot_", out_prefix, "_templateStyle.pdf"), p_biplot, width=9, height=8)
  if (save_plots) ggsave(paste0("Fig_PCA_biplot_", out_prefix, "_templateStyle.png"), p_biplot, width=9, height=8, dpi=dpi_png)

  # ---- Final score table (HydroID + Level + Landscape pattern score)
  need_cols <- c(id_col, level_col)
  miss2 <- need_cols[!need_cols %in% names(df_z)]
  if(length(miss2) > 0) stop(paste("缺少这些列，无法导出最终得分表：", paste(miss2, collapse=", ")))

  score_out <- df_z[pca_res$keep, c(id_col, level_col), drop=FALSE]
  score_out[["Landscape pattern score"]] <- df_z$LandscapeScore_PCA[pca_res$keep]
  score_out <- score_out %>% arrange(.data[[id_col]])
  write.csv(score_out, "Landscape_pattern_score_final.csv", row.names=FALSE)

  invisible(score_out)
}


#======================================================================
# 2) MODULE B/C/D: General process modules (subbasin biplot + ggnewscale)
#======================================================================
run_process_subbasin <- function(
  workdir,
  infile,
  metric_order,
  indicator_type_map,
  log_vars = character(0),
  dir_vec,
  score_name = "ProcessScore",
  final_label = "Process score",
  thr = 0.80,
  subbasin_colors = eeqi_pal_subbasin,
  type_colors_arrow = c("Type1"="#009E73"),
  facet_ncol = 3,
  fig_stub = "process",
  score_sign_lock = NULL,
  w_fig = 10, h_fig = 7
){
  if(!dir.exists(workdir)) dir.create(workdir, recursive = TRUE)
  setwd(workdir)

  df_raw <- read.csv(infile, stringsAsFactors = FALSE, check.names = FALSE)
  if(!"HydroID" %in% names(df_raw)) stop("缺少 HydroID 列")
  if(!"subbasin" %in% names(df_raw)) stop("缺少 subbasin 列")

  miss <- metric_order[!metric_order %in% names(df_raw)]
  if(length(miss) > 0) stop(paste("缺少指标列：", paste(miss, collapse = ", ")))

  df_raw[metric_order] <- lapply(df_raw[metric_order], to_numeric_clean)
  df_raw$subbasin <- trimws(df_raw$subbasin)

  ok_sub <- names(subbasin_colors)
  if(!all(unique(df_raw$subbasin) %in% ok_sub)){
    cat("subbasin unique values:\n")
    print(unique(df_raw$subbasin))
    stop("subbasin 列中存在非 Huntai/Liao 的值，请检查拼写是否一致。")
  }
  df_raw$subbasin <- factor(df_raw$subbasin, levels = ok_sub)

  df_long_raw <- make_long(df_raw, metric_order, indicator_type_map, metric_order)

  p_hist_raw <- ggplot(df_long_raw, aes(x=value)) +
    geom_histogram(aes(y=after_stat(density), fill=Type),
                   bins=30, color="grey30", alpha=0.75, na.rm=TRUE) +
    geom_density(color="grey30", linewidth=0.9, na.rm=TRUE) +
    facet_wrap(~metric, scales="free", ncol=facet_ncol) +
    scale_fill_manual(values=type_colors_arrow) +
    theme_bw(base_size=11) +
    theme(strip.text=element_text(face="bold"),
          panel.grid=element_blank(),
          legend.position="bottom") +
    labs(x=NULL, y="Density", fill="Indicator type")
  save_pdf_png(paste0("Fig_", fig_stub, "_hist_density_raw_SCI"), p_hist_raw, w_fig, h_fig, dpi_png)

  p_qq_raw <- ggplot(df_long_raw, aes(sample=value)) +
    stat_qq(aes(color=Type), size=0.9, alpha=0.85, na.rm=TRUE) +
    stat_qq_line(color="grey30", linewidth=0.9, na.rm=TRUE) +
    facet_wrap(~metric, scales="free", ncol=facet_ncol) +
    scale_color_manual(values=type_colors_arrow) +
    theme_bw(base_size=11) +
    theme(strip.text=element_text(face="bold"),
          panel.grid=element_blank(),
          legend.position="bottom") +
    labs(x="Theoretical Quantiles", y="Sample Quantiles", color="Indicator type")
  save_pdf_png(paste0("Fig_", fig_stub, "_qq_raw_SCI"), p_qq_raw, w_fig, h_fig, dpi_png)

  log_vars <- intersect(log_vars, metric_order)
  df_log <- df_raw
  if(length(log_vars) > 0){
    df_log[log_vars] <- lapply(df_log[log_vars], function(x) log(x + 1))
  }
  write.csv(df_log, paste0(fig_stub, "_log.csv"), row.names=FALSE)

  vars_norm <- intersect(names(dir_vec), metric_order)
  df_mm <- df_log
  for(v in vars_norm){
    df_mm[[v]] <- minmax_xuhq(df_log[[v]], dir_vec[[v]])
  }
  write.csv(df_mm, paste0(fig_stub, "_minmax.csv"), row.names=FALSE)

  df_z <- df_mm
  df_z[vars_norm] <- lapply(df_mm[vars_norm], zscore)
  df_z$subbasin <- df_raw$subbasin
  write.csv(df_z, paste0(fig_stub, "_zscore.csv"), row.names=FALSE)

  pca_res <- pca_weighted_score(df_z, vars_norm, thr = thr)

  # PCA eigenvector signs are arbitrary. Preserve the historical ecological
  # PC orientations using the dot product with archived loading vectors.
  if (fig_stub == "ecology") {
    reference <- read.csv(file.path(auth, "ecology_PCA_reference_loadings.csv"))
    k <- pca_res$k
    stopifnot(k == 2L, !anyDuplicated(reference$indicator),
              setequal(rownames(pca_res$pca$rotation), reference$indicator))
    ref <- as.matrix(reference[match(rownames(pca_res$pca$rotation),
                    reference$indicator), paste0("PC", seq_len(k)), drop=FALSE])
    dot <- colSums(ref * pca_res$pca$rotation[,seq_len(k),drop=FALSE])
    stopifnot(all(is.finite(dot)), all(abs(dot) > 0.5))
    multiplier <- sign(dot)
    pca_res$pca$rotation[,seq_len(k)] <- sweep(pca_res$pca$rotation[,seq_len(k),drop=FALSE],2,multiplier,"*")
    pca_res$pca$x[,seq_len(k)] <- sweep(pca_res$pca$x[,seq_len(k),drop=FALSE],2,multiplier,"*")
    pca_res$scores <- as.data.frame(pca_res$pca$x)
    pca_res$comp <- as.numeric(as.matrix(pca_res$scores[,seq_len(k),drop=FALSE]) %*% pca_res$weights)
    write.csv(data.frame(component=paste0("PC",seq_len(k)), prealignment_dot=dot,
                         multiplier=multiplier, variance_fraction=pca_res$var_exp[seq_len(k)],
                         weight=pca_res$weights), "ecology_PC_orientation_QA.csv", row.names=FALSE)
  }

  pca_res <- lock_retained_pc_orientation(pca_res, fig_stub)

  cat(fig_stub, ": Using first", pca_res$k, "PCs (cum var >= ", thr, ")\n")

  # The anchor determines only the arbitrary sign of the PCA-derived score.
  # It is not added as an indicator and does not alter PCA weights or retention.
  if(!is.null(score_sign_lock)){
    if(!identical(score_sign_lock, "lower_socioeconomic_intensity")){
      stop("Unknown score_sign_lock: ", score_sign_lock)
    }

    socioeconomic_intensity_anchor <- rowMeans(
      df_z[pca_res$keep, vars_norm, drop = FALSE],
      na.rm = FALSE
    )
    pre_lock_rho <- suppressWarnings(cor(
      pca_res$comp,
      socioeconomic_intensity_anchor,
      method = "spearman",
      use = "complete.obs"
    ))
    if(!is.finite(pre_lock_rho)) stop("Pro_SES sign lock correlation is not finite.")

    sign_flipped <- pre_lock_rho > 0
    if(sign_flipped) pca_res$comp <- -pca_res$comp

    post_lock_rho <- suppressWarnings(cor(
      pca_res$comp,
      socioeconomic_intensity_anchor,
      method = "spearman",
      use = "complete.obs"
    ))
    if(!is.finite(post_lock_rho) || post_lock_rho > 0){
      stop("Pro_SES sign lock failed: higher scores must represent lower socioeconomic intensity.")
    }

    sign_lock_qa <- data.frame(
      score = score_name,
      anchor = "mean of same-direction preprocessed socioeconomic indicators",
      required_relationship = "negative Spearman correlation",
      pre_lock_spearman_rho = pre_lock_rho,
      sign_flipped = sign_flipped,
      post_lock_spearman_rho = post_lock_rho,
      stringsAsFactors = FALSE
    )
    write.csv(
      sign_lock_qa,
      paste0(fig_stub, "_score_sign_lock_QA.csv"),
      row.names = FALSE
    )
    cat(
      fig_stub, " sign lock: pre rho =", pre_lock_rho,
      "; flipped =", sign_flipped,
      "; post rho =", post_lock_rho, "\n"
    )
  }

  df_z[[score_name]] <- NA_real_
  df_z[[score_name]][pca_res$keep] <- pca_res$comp
  write.csv(df_z, paste0(fig_stub, "_score_full.csv"), row.names=FALSE)

  site <- data.frame(
    PC1 = pca_res$scores$PC1,
    PC2 = pca_res$scores$PC2,
    subbasin = df_z$subbasin[pca_res$keep]
  )

  load <- as.data.frame(pca_res$pca$rotation[, 1:2])
  load$metric <- rownames(load)
  load <- dplyr::left_join(load, indicator_type_map, by="metric")

  arrow_scale <- 0.8 * min(diff(range(site$PC1, na.rm=TRUE)),
                           diff(range(site$PC2, na.rm=TRUE)))
  load$PC1 <- load$PC1 * arrow_scale
  load$PC2 <- load$PC2 * arrow_scale

  p_biplot <- ggplot(site, aes(PC1, PC2)) +
    geom_hline(yintercept=0, linewidth=0.9, color="black") +
    geom_vline(xintercept=0, linewidth=0.9, color="black") +
    stat_ellipse(aes(fill=subbasin),
                 type="norm", level=0.95,
                 geom="polygon", alpha=0.18, color=NA) +
    stat_ellipse(aes(color=subbasin),
                 type="norm", level=0.95,
                 linewidth=0.9, linetype="dashed") +
    geom_point(aes(color=subbasin), size=2.1, alpha=0.88) +
    scale_color_manual(name="Subbasin", values=subbasin_colors) +
    scale_fill_manual(name="Subbasin", values=subbasin_colors) +
    ggnewscale::new_scale_color() +
    geom_segment(
      data=load,
      aes(x=0,y=0,xend=PC1,yend=PC2,color=Type),
      arrow=arrow(length=grid::unit(0.25,"cm")),
      linewidth=1.05,
      inherit.aes=FALSE
    ) +
    geom_text_repel(
      data=load,
      aes(PC1,PC2,label=metric,color=Type),
      size=4.2,
      show.legend=FALSE,
      inherit.aes=FALSE
    ) +
    scale_color_manual(name=paste0(final_label, " indicators"),
                       values=type_colors_arrow) +
    labs(
      x=paste0("PCA1 (", round(100*pca_res$var_exp[1],1), "%)"),
      y=paste0("PCA2 (", round(100*pca_res$var_exp[2],1), "%)")
    ) +
    theme_classic(base_size=14) +
    theme(axis.title=element_text(face="bold"),
          axis.text=element_text(color="black"),
          legend.title=element_text(face="bold"),
          legend.position="right",
          legend.box="vertical")

  if (save_plots) ggsave(paste0("Fig_PCA_biplot_", fig_stub, "_bySubbasin_SCI.pdf"),
         p_biplot, width=9.5, height=8.5)
  if (save_plots) ggsave(paste0("Fig_PCA_biplot_", fig_stub, "_bySubbasin_SCI.png"),
         p_biplot, width=9.5, height=8.5, dpi=dpi_png)

  score_out <- df_z[pca_res$keep, "HydroID", drop=FALSE]
  score_out[[final_label]] <- df_z[[score_name]][pca_res$keep]
  score_out <- score_out %>% arrange(HydroID)
  write.csv(score_out, paste0(fig_stub, "_score_final.csv"), row.names=FALSE)

  invisible(score_out)
}


#======================================================================
# 3) RUN ALL MODULES: archived analysis-ready inputs, Stage-1 output folder
#======================================================================

base_in_dir <- processed
base_out_dir <- file.path(work, "03_STAGE1_MODULES")

dir.create(base_out_dir, showWarnings = FALSE, recursive = TRUE)
for(.d in c("landscape", "ecology", "social_economy", "environment", "index_scores")){
  dir.create(file.path(base_out_dir, .d), showWarnings = FALSE, recursive = TRUE)
}

#---------------------------
# A) Landscape pattern
#---------------------------
run_landscape_pattern(
  workdir    = file.path(base_out_dir, "landscape"),
  infile     = file.path(base_in_dir, "landscape", "landscape_all.csv"),
  pca_thr    = 0.80,
  out_prefix = "landscape"
)

#---------------------------
# B) Ecological process
#---------------------------
eco_metric_order <- c("WY","WC","SC","C_Sin","C_Sto","Bio","HQ")
eco_type_map <- data.frame(
  metric = eco_metric_order,
  Type   = rep("Ecosystem service function", length(eco_metric_order)),
  stringsAsFactors = FALSE
)
eco_type_map$Type <- factor(eco_type_map$Type, levels="Ecosystem service function")
eco_type_colors_arrow <- c("Ecosystem service function" = eeqi_col_green)
eco_log_vars <- c("WC","SC","C_Sin","C_Sto","Bio","HQ")
eco_dir <- c(WY=1, WC=1, SC=1, C_Sin=1, C_Sto=1, Bio=1, HQ=1)

run_process_subbasin(
  workdir = file.path(base_out_dir, "ecology"),
  infile  = file.path(base_in_dir, "ecological_functioning", "Ecology.csv"),
  metric_order = eco_metric_order,
  indicator_type_map = eco_type_map,
  log_vars = eco_log_vars,
  dir_vec  = eco_dir,
  score_name = "EcoProcessScore",
  final_label = "Ecological process score",
  thr = 0.80,
  type_colors_arrow = eco_type_colors_arrow,
  facet_ncol = 2,
  fig_stub = "ecology",
  w_fig = 8.5, h_fig = 9.5
)

#---------------------------
# C) Socio-economic process
#---------------------------
soc_metric_order <- c("GDP","GDPD","Pop","Pop_den","ANL","BLP","HNLA","TD","TNL")
soc_type_map <- data.frame(
  metric = soc_metric_order,
  Type = c("Economy","Economy","Population","Population", rep("Construction", 5)),
  stringsAsFactors = FALSE
)
soc_type_map$Type <- factor(soc_type_map$Type, levels=c("Economy","Population","Construction"))
soc_type_colors_arrow <- eeqi_pal_soc_type
soc_log_vars <- c("GDP","GDPD","Pop","Pop_den","ANL","HNLA","TNL")
soc_dir <- setNames(rep(1, length(soc_metric_order)), soc_metric_order)

run_process_subbasin(
  workdir = file.path(base_out_dir, "social_economy"),
  infile  = file.path(base_in_dir, "socioeconomic", "Social_economy.csv"),
  metric_order = soc_metric_order,
  indicator_type_map = soc_type_map,
  log_vars = soc_log_vars,
  dir_vec  = soc_dir,
  score_name = "SocioEconomicScore",
  final_label = "Socio-economic process score",
  thr = 0.80,
  type_colors_arrow = soc_type_colors_arrow,
  facet_ncol = 3,
  fig_stub = "social_economy",
  score_sign_lock = "lower_socioeconomic_intensity",
  w_fig = 10, h_fig = 7
)

#---------------------------
# D) Environmental process
#---------------------------
env_metric_order <- c(
  "TN","TP","CO","NO2","O3","PM10","SO2","PM2.5","As","Cd","Cr","Cu","Hg","Ni","Pb","Zn"
)
env_type_map <- data.frame(
  metric = env_metric_order,
  Type = c(rep("Hydrological process", 2),
           rep("Atmosphere process", 6),
           rep("Soil process", 8)),
  stringsAsFactors = FALSE
)
env_type_map$Type <- factor(env_type_map$Type,
                            levels=c("Hydrological process","Atmosphere process","Soil process"))
env_type_colors_arrow <- eeqi_pal_env_type
env_log_vars <- c("CO","NO2","PM10","SO2","PM2.5","Cd","Hg","Cu")
env_dir <- setNames(rep(-1, length(env_metric_order)), env_metric_order)

run_process_subbasin(
  workdir = file.path(base_out_dir, "environment"),
  infile  = file.path(base_in_dir, "environmental_quality", "Environment.csv"),
  metric_order = env_metric_order,
  indicator_type_map = env_type_map,
  log_vars = env_log_vars,
  dir_vec  = env_dir,
  score_name = "EnvironmentalProcessScore",
  final_label = "Environmental process score",
  thr = 0.80,
  type_colors_arrow = env_type_colors_arrow,
  facet_ncol = 4,
  fig_stub = "environment",
  w_fig = 14, h_fig = 14
)


#======================================================================
# 4) MERGE module scores by HydroID -> HydroID_scores_all_modules.csv
#     Final columns:
#     HydroID, Pat_ESS, Pat_LSS, Pat_PSS, Pat_LanS, Pro_SES, Pro_EcoS, Pro_EnvS
#======================================================================

# ---- Input files produced above (relative to each module workdir)
path_landscape <- file.path(base_out_dir, "landscape", "landscape_standardized_with_PCA_score.csv")
path_ecology   <- file.path(base_out_dir, "ecology", "ecology_score_full.csv")
path_social    <- file.path(base_out_dir, "social_economy", "social_economy_score_full.csv")
path_env       <- file.path(base_out_dir, "environment", "environment_score_full.csv")

out_dir  <- file.path(base_out_dir, "index_scores")
if(!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
out_file <- file.path(out_dir, "HydroID_scores_all_modules.csv")

# ---- Landscape wide by Level
land_raw <- read_csv_safely(path_landscape)
must_have_cols(land_raw, c("HydroID","Level","LandscapeScore_PCA"), "Landscape file")

land_wide <- land_raw %>%
  mutate(HydroID = as.integer(HydroID),
         Level   = as.character(Level)) %>%
  group_by(HydroID, Level) %>%
  summarise(LandscapeScore_PCA = mean(LandscapeScore_PCA, na.rm = TRUE), .groups = "drop") %>%
  tidyr::pivot_wider(
    names_from   = Level,
    values_from  = LandscapeScore_PCA,
    names_prefix = "Landscape_"
  )

need_level_cols <- c("Landscape_ES","Landscape_LS","Landscape_PS","Landscape_landscape")
for(cc in need_level_cols) if(!cc %in% names(land_wide)) land_wide[[cc]] <- NA_real_

# ---- Process scores (pick score column robustly)
soc_raw <- read_csv_safely(path_social)
eco_raw <- read_csv_safely(path_ecology)
env_raw <- read_csv_safely(path_env)

must_have_cols(soc_raw, c("HydroID"), "Social-economy file")
must_have_cols(eco_raw, c("HydroID"), "Ecology file")
must_have_cols(env_raw, c("HydroID"), "Environment file")

soc_score_col <- pick_score_col(soc_raw, c("SocioEconomicScore","SocioeconomicScore","Socio_Economic_Score"))
eco_score_col <- pick_score_col(eco_raw, c("EcoProcessScore","EcologicalProcessScore","EcologyScore"))
env_score_col <- pick_score_col(env_raw, c("EnvironmentalProcessScore","EnvProcessScore","EnvironmentScore"))

soc <- soc_raw %>%
  transmute(HydroID = as.integer(HydroID),
            SocioEconomicScore = .data[[soc_score_col]])

eco <- eco_raw %>%
  transmute(HydroID = as.integer(HydroID),
            EcoProcessScore = .data[[eco_score_col]])

env <- env_raw %>%
  transmute(HydroID = as.integer(HydroID),
            EnvironmentalProcessScore = .data[[env_score_col]])

merged <- land_wide %>%
  full_join(soc, by="HydroID") %>%
  full_join(eco, by="HydroID") %>%
  full_join(env, by="HydroID") %>%
  arrange(HydroID) %>%
  transmute(
    HydroID,
    Pat_ESS  = Landscape_ES,
    Pat_LSS  = Landscape_LS,
    Pat_PSS  = Landscape_PS,
    Pat_LanS = Landscape_landscape,
    Pro_SES  = SocioEconomicScore,
    Pro_EcoS = EcoProcessScore,
    Pro_EnvS = EnvironmentalProcessScore
  )

cat("==== Coverage summary ====\n")
cat("Landscape HydroID:", dplyr::n_distinct(land_wide$HydroID), "\n")
cat("Socio HydroID:", dplyr::n_distinct(soc$HydroID), "\n")
cat("Eco HydroID:", dplyr::n_distinct(eco$HydroID), "\n")
cat("Env HydroID:", dplyr::n_distinct(env$HydroID), "\n")
cat("Merged HydroID:", dplyr::n_distinct(merged$HydroID), "\n\n")

cat("NA counts in merged columns:\n")
print(colSums(is.na(merged)))

readr::write_csv(merged, out_file, na = "")
cat("\nSaved to:\n", out_file, "\n")

#======================================================================
# END
#======================================================================
