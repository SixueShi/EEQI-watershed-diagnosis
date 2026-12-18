# =========================================================
# Part0_EEQI_common_style.R
# Unified publication palette for Parts 1-10
# Main tone: red-blue; multi-element categories: green-orange-blue-pink
# Palette is aligned with the original EEQI0123 scripts.
# =========================================================

if (!exists("theme_eeqi_paper", inherits = FALSE)) {
  eeqi_col_red        <- "#D73027"
  eeqi_col_red_light  <- "#F4A6A3"
  eeqi_col_blue       <- "#4575B4"
  eeqi_col_blue_dark  <- "#2B5C9A"
  eeqi_col_blue_light <- "#A6C8E0"
  eeqi_col_green      <- "#009E73"
  eeqi_col_orange     <- "#E69F00"
  eeqi_col_pink       <- "#CC79A7"
  eeqi_col_purple     <- "#9632B8"
  eeqi_col_teal       <- eeqi_col_green
  eeqi_col_teal_dark  <- "#007C66"
  eeqi_col_gray       <- "#7F7F7F"
  eeqi_col_dark       <- "#333333"
  eeqi_col_light      <- "#F7F7F7"
  eeqi_col_border     <- "#CFCFCF"

  eeqi_pal_subbasin <- c(
    "Huntai subbasin"     = eeqi_col_red,
    "Liao river subbasin" = eeqi_col_blue
  )

  eeqi_pal_program4 <- c(
    "Ecological process"      = eeqi_col_green,
    "Environmental process"   = eeqi_col_orange,
    "Social-economic process" = eeqi_col_blue,
    "Landscape pattern"       = eeqi_col_pink
  )

  eeqi_pal_program5 <- c(
    "Landscape pattern"       = eeqi_col_pink,
    "Social-economic process" = eeqi_col_blue,
    "Ecological process"      = eeqi_col_green,
    "Environmental process"   = eeqi_col_orange,
    "Geographical effect"     = eeqi_col_gray
  )

  eeqi_pal_level <- c(
    "Production space" = eeqi_col_orange,
    "Ecological space" = eeqi_col_green,
    "Living space"     = eeqi_col_blue,
    "Landscape"        = eeqi_col_pink
  )

  eeqi_pal_landscape_metric <- c(
    "Area metrics"         = eeqi_col_blue,
    "Edge metrics"         = eeqi_col_orange,
    "Shape metrics"        = eeqi_col_green,
    "Connectivity metrics" = eeqi_col_pink,
    "Division metrics"     = eeqi_col_red,
    "Aggregation metrics"  = eeqi_col_gray
  )

  eeqi_pal_part2_type <- c(
    "Landscape pattern" = eeqi_col_green,
    "Process"           = eeqi_col_orange
  )

  eeqi_pal_soc_type <- c(
    "Population"   = eeqi_col_green,
    "Economy"      = eeqi_col_orange,
    "Construction" = eeqi_col_pink
  )

  eeqi_pal_env_type <- c(
    "Hydrological process" = eeqi_col_green,
    "Atmosphere process"   = eeqi_col_orange,
    "Soil process"         = eeqi_col_pink
  )

  eeqi_pal_shap_div <- c(eeqi_col_blue, eeqi_col_light, eeqi_col_red)
  eeqi_pal_resp_seq <- c(eeqi_col_blue, eeqi_col_blue_light, eeqi_col_red_light, eeqi_col_red)
  eeqi_pal_seq_eeq  <- c(eeqi_col_blue_light, eeqi_col_light, eeqi_col_red_light, eeqi_col_red)

  theme_eeqi_paper <- function(base_size = 11) {
    ggplot2::theme_bw(base_size = base_size) +
      ggplot2::theme(
        panel.grid.minor = ggplot2::element_blank(),
        panel.grid.major = ggplot2::element_line(color = "#E8E8E8", linewidth = 0.3),
        panel.border = ggplot2::element_rect(color = "#666666", fill = NA, linewidth = 0.5),
        strip.background = ggplot2::element_rect(fill = "white", color = "#808080", linewidth = 0.4),
        strip.text = ggplot2::element_text(face = "bold", color = "black"),
        axis.text = ggplot2::element_text(color = "black"),
        axis.title = ggplot2::element_text(color = "black"),
        legend.background = ggplot2::element_blank(),
        legend.key = ggplot2::element_blank(),
        plot.title = ggplot2::element_text(face = "bold", color = "black"),
        plot.subtitle = ggplot2::element_text(color = "#555555")
      )
  }
}
