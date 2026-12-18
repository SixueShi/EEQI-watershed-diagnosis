# -*- coding: utf-8 -*-
"""Fig. 5 — final R11 reference. Historical V9 layout; focal, neighborhood and upstream diagnostics, aligned river styling and UTM map extent. Input/output paths supplied by run_R12A.py."""

from pathlib import Path
import zipfile
import warnings


import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.gridspec import GridSpec
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    TwoSlopeNorm,
    BoundaryNorm,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon


# ============================================================
# 1. PATHS
# ============================================================

import os
EXTRACT_DIR = Path(os.environ["EEQI_FIG_INPUT"])
STATIC_DIR = Path(os.environ["EEQI_FIG_STATIC"])
OUTPUT_DIR = Path(os.environ["EEQI_FIG_OUTPUT"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FILE_IMPORTANCE = EXTRACT_DIR / "Fig5a_all21_predictor_importance.csv"
FILE_ORIGIN = EXTRACT_DIR / "Fig5a_spatial_origin_summary.csv"
FILE_MASTER = EXTRACT_DIR / "Fig5_master_187.csv"
FILE_SUBS = STATIC_DIR / "subwatersheds.gpkg"
FILE_RIVERS = STATIC_DIR / "major_rivers.gpkg"

# ============================================================
# 3. READ DATA
# ============================================================

importance = pd.read_csv(FILE_IMPORTANCE)
origin = pd.read_csv(FILE_ORIGIN)
master = pd.read_csv(FILE_MASTER)
subs = gpd.read_file(FILE_SUBS)[["HydroID", "geometry"]].to_crs("EPSG:32651")
rivers = gpd.read_file(FILE_RIVERS).to_crs("EPSG:32651")


# ============================================================
# 4. BASIC QA
# ============================================================

required_importance = {
    "predictor",
    "spatial_origin",
    "mean_abs_SHAP",
}

required_master = {
    "HydroID",
    "Pro_EcoS_SHAP",
    "local_abs_SHAP",
    "neighborhood_abs_SHAP",
    "upstream_abs_SHAP_model",
    "total_abs_SHAP",
    "headwater_status",
    "n_upstream_ancestors",
}

missing = required_importance - set(importance.columns)
if missing:
    raise ValueError(f"Missing columns in importance table: {missing}")

missing = required_master - set(master.columns)
if missing:
    raise ValueError(f"Missing columns in master table: {missing}")

if len(master) != 187:
    raise AssertionError(f"Expected 187 master rows; got {len(master)}")


# ============================================================
# 5. SPATIAL MERGE
# ============================================================

subs["HydroID"] = pd.to_numeric(subs["HydroID"], errors="coerce")
master["HydroID"] = pd.to_numeric(master["HydroID"], errors="coerce")

if len(subs) != 187 or set(subs.HydroID) != set(master.HydroID) or not subs.HydroID.is_unique or not master.HydroID.is_unique:
    raise ValueError("Geometry and model HydroID sets differ")

gdf = subs.merge(
    master[
        [
            "HydroID",
            "Pro_EcoS_SHAP",
            "local_abs_SHAP",
            "neighborhood_abs_SHAP",
            "upstream_abs_SHAP_model",
            "total_abs_SHAP",
            "headwater_status",
            "n_upstream_ancestors",
        ]
    ],
    on="HydroID",
    how="left",
    suffixes=("_geom", "_data"),
)

if rivers.crs != gdf.crs:
    rivers = rivers.to_crs(gdf.crs)

if gdf["Pro_EcoS_SHAP"].isna().any():
    raise AssertionError("Missing Pro_EcoS_SHAP after spatial merge")


# Resolve duplicate columns after merge
if "headwater_status_data" in gdf.columns:
    HEADWATER_COL = "headwater_status_data"
elif "headwater_status" in gdf.columns:
    HEADWATER_COL = "headwater_status"
else:
    HEADWATER_COL = "headwater_status_geom"

if "n_upstream_ancestors_data" in gdf.columns:
    UPSTREAM_N_COL = "n_upstream_ancestors_data"
elif "n_upstream_ancestors" in gdf.columns:
    UPSTREAM_N_COL = "n_upstream_ancestors"
else:
    UPSTREAM_N_COL = "n_upstream_ancestors_geom"


# ============================================================
# 6. DERIVED ATTRIBUTION SHARES
# ============================================================

gdf["neighborhood_share_pct"] = (
    100.0 * gdf["neighborhood_abs_SHAP"] / gdf["total_abs_SHAP"]
)

gdf["upstream_share_pct"] = (
    100.0 * gdf["upstream_abs_SHAP_model"] / gdf["total_abs_SHAP"]
)


# ============================================================
# 7. PANEL-A DATA
# ============================================================

if "rank_within_origin" not in importance.columns:
    importance["rank_within_origin"] = (
        importance.groupby("spatial_origin")["mean_abs_SHAP"]
        .rank(method="first", ascending=False)
    )

local = (
    importance[importance["spatial_origin"] == "Focal"]
    .sort_values("rank_within_origin")
    .copy()
)

origin_pct = origin.set_index("spatial_origin")["percentage"]
pct_local = float(origin_pct["Focal"])
pct_neighbor = float(origin_pct["Neighborhood"])
pct_upstream = float(origin_pct["Upstream"])


# ============================================================
# 8. GLOBAL STYLE
# ============================================================

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


# ============================================================
# 9. COLOR SYSTEM
# ============================================================

# Spatial-origin colors
COLOR_LOCAL = "#0874BD"
COLOR_NEIGHBOR = "#E98400"
COLOR_UPSTREAM = "#A44CB6"

# Module colors aligned to the PCA figure used elsewhere in the manuscript
MODULE_COLORS = {
    "Landscape configuration": "#2F8C7A",
    "Ecological functioning": "#4E6F89",
    "Environmental quality": "#B57B18",
    "Socioeconomic activity": "#A35A43",
}


def classify_module(predictor: str) -> str:
    predictor = str(predictor)
    if predictor.startswith("Pat_"):
        return "Landscape configuration"
    if predictor.startswith("Pro_Eco"):
        return "Ecological functioning"
    if predictor.startswith("Pro_Env"):
        return "Environmental quality"
    if predictor.startswith("Pro_SES"):
        return "Socioeconomic activity"
    return "Landscape configuration"


local["module_group"] = local["predictor"].map(classify_module)
local["module_color"] = local["module_group"].map(MODULE_COLORS)


# Panel b: signed diverging palette
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "signed_shap",
    [
        "#2166AC",
        "#67A9CF",
        "#D1E5F0",
        "#F7F7F7",
        "#FDDBC7",
        "#EF8A62",
        "#B2182B",
    ],
)

# Panel c: muted champagne -> ochre -> bronze
# Distinct from Fig.4b green-blue, panel-b blue/red, and panel-d purple.
NEIGH_COLORS = [
    "#F7F3E8",  # 0-5
    "#EADDBB",  # 5-10
    "#D7BE82",  # 10-15
    "#B8924F",  # 15-20
    "#86652F",  # 20-35
]
CMAP_NEIGH = ListedColormap(NEIGH_COLORS, name="neighborhood_bronze")

# Panel d: muted lavender -> plum
UPSTREAM_COLORS = [
    "#F5F0F8",  # 0-1
    "#DDD1E8",  # 1-2
    "#B79CCC",  # 2-5
    "#74518E",  # >=5
]
CMAP_UPSTREAM = ListedColormap(UPSTREAM_COLORS, name="upstream_plum")


# ============================================================
# 10. RIVER SETTINGS
# ============================================================

RIVER_COLORS = {
    "Daliao River": "#E31A1C",
    "Taizi River": "#FF7F0E",
    "Liao River": "#0756A6",
    "Hun River": "#D46BE5",
}

RIVER_NAME_MAP = {
    "大辽河": "Daliao River",
    "太子河": "Taizi River",
    "辽河": "Liao River",
    "浑河": "Hun River",
    "Daliao River": "Daliao River",
    "Taizi River": "Taizi River",
    "Liao River": "Liao River",
    "Hun River": "Hun River",
}

possible_river_fields = [
    "display_name",
    "河流名",
    "river_name",
    "name",
    "Name",
    "NAME",
    "river",
    "River",
]

RIVER_FIELD = None
for field in possible_river_fields:
    if field in rivers.columns:
        RIVER_FIELD = field
        break


# ============================================================
# 11. HELPERS
# ============================================================

def add_panel_border(ax, color="#8A8A8A", linewidth=0.65):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(linewidth)


def add_north_arrow(
    ax,
    x=0.945,
    y=0.880,
    height=0.064,
    width=0.026,
):
    ax.text(
        x,
        y + height * 0.78,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.5,
        zorder=100,
    )

    outer = np.array(
        [
            [x, y + height * 0.56],
            [x - width * 0.48, y - height * 0.45],
            [x, y - height * 0.17],
            [x + width * 0.48, y - height * 0.45],
        ]
    )

    ax.add_patch(
        Polygon(
            outer,
            closed=True,
            transform=ax.transAxes,
            facecolor="black",
            edgecolor="black",
            linewidth=0.45,
            clip_on=False,
            zorder=100,
        )
    )

    inner = np.array(
        [
            [x, y + height * 0.42],
            [x, y - height * 0.11],
            [x + width * 0.30, y - height * 0.34],
        ]
    )

    ax.add_patch(
        Polygon(
            inner,
            closed=True,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="white",
            linewidth=0,
            clip_on=False,
            zorder=101,
        )
    )


def add_scale_bar(
    ax,
    length_km=100,
    x_frac=0.028,
    y_frac=0.004,
    box_alpha=0.92,
):
    """
    Fig.4-style thin-line scale bar with a subtle white backing box.
    This avoids overlap with mapped subwatersheds / rivers in the
    lower-left corner while keeping the map clean in Word.
    Ticks remain every 25 km, but only 0 / 50 / 100 km are labelled.
    """
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    xr = xmax - xmin
    yr = ymax - ymin

    x0 = xmin + x_frac * xr
    y0 = ymin + y_frac * yr

    tick_h = yr * 0.015
    length_m = length_km * 1000.0

    # white backing box to avoid visual overlap with the map
    pad_x = xr * 0.010
    pad_y = yr * 0.008
    box_w = length_m + xr * 0.085
    box_h = tick_h * 3.2 + pad_y * 2

    ax.add_patch(
        Rectangle(
            (x0 - pad_x, y0 - pad_y),
            box_w,
            box_h,
            facecolor="white",
            edgecolor="#D9D9D9",
            linewidth=0.35,
            alpha=box_alpha,
            zorder=58,
        )
    )

    ax.plot(
        [x0, x0 + length_m],
        [y0, y0],
        color="black",
        linewidth=0.80,
        zorder=60,
    )

    for km in [0, 25, 50, 75, 100]:
        xx = x0 + km * 1000.0
        ax.plot(
            [xx, xx],
            [y0, y0 + tick_h],
            color="black",
            linewidth=0.65,
            zorder=61,
        )

    for km, label in [(0, "0"), (50, "50")]:
        xx = x0 + km * 1000.0
        ax.text(
            xx,
            y0 + tick_h * 1.45,
            label,
            ha="center",
            va="bottom",
            fontsize=6.8,
            zorder=62,
        )

    ax.text(
        x0 + length_m,
        y0 + tick_h * 1.45,
        "100 km",
        ha="left",
        va="bottom",
        fontsize=6.8,
        zorder=62,
    )


def plot_rivers(ax):
    if RIVER_FIELD is None:
        rivers.plot(
            ax=ax,
            color=RIVER_COLORS["Hun River"],
            linewidth=1.10,
            zorder=20,
        )
        return

    raw_values = rivers[RIVER_FIELD].dropna().astype(str).unique()

    for raw_name in raw_values:
        display_name = RIVER_NAME_MAP.get(raw_name)

        if display_name is None:
            if "大辽" in raw_name or "Daliao" in raw_name:
                display_name = "Daliao River"
            elif "太子" in raw_name or "Taizi" in raw_name:
                display_name = "Taizi River"
            elif "浑" in raw_name or "Hun" in raw_name:
                display_name = "Hun River"
            elif raw_name == "辽河" or raw_name == "Liao River":
                display_name = "Liao River"

        if display_name is None:
            continue

        subset = rivers[rivers[RIVER_FIELD].astype(str) == raw_name]
        subset.plot(
            ax=ax,
            color=RIVER_COLORS[display_name],
            linewidth=1.12,
            zorder=20,
        )


def river_handles():
    handles = [
        Line2D(
            [0], [0],
            color=RIVER_COLORS["Daliao River"],
            lw=1.4,
            label="Daliao River",
        ),
        Line2D(
            [0], [0],
            color=RIVER_COLORS["Taizi River"],
            lw=1.4,
            label="Taizi River",
        ),
        Line2D(
            [0], [0],
            color=RIVER_COLORS["Liao River"],
            lw=1.4,
            label="Liao River",
        ),
        Line2D(
            [0], [0],
            color=RIVER_COLORS["Hun River"],
            lw=1.4,
            label="Hun River",
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor="#444444",
            linewidth=0.70,
            label="Subwatershed boundary",
        ),
    ]
    return handles


def add_river_legend(
    frame,
    x=0.42,
    y=0.006,
    fontsize=6.6,
):
    frame.legend(
        handles=river_handles(),
        loc="lower left",
        bbox_to_anchor=(x, y),
        frameon=False,
        ncol=2,
        handlelength=1.60,
        handletextpad=0.40,
        columnspacing=0.70,
        labelspacing=0.30,
        borderaxespad=0,
        fontsize=fontsize,
    )


def module_handles():
    return [
        Line2D(
            [0], [0],
            color=MODULE_COLORS["Landscape configuration"],
            marker="o", lw=1.5, markersize=4,
            label="Landscape configuration",
        ),
        Line2D(
            [0], [0],
            color=MODULE_COLORS["Ecological functioning"],
            marker="o", lw=1.5, markersize=4,
            label="Ecological functioning",
        ),
        Line2D(
            [0], [0],
            color=MODULE_COLORS["Environmental quality"],
            marker="o", lw=1.5, markersize=4,
            label="Environmental quality",
        ),
        Line2D(
            [0], [0],
            color=MODULE_COLORS["Socioeconomic activity"],
            marker="o", lw=1.5, markersize=4,
            label="Socioeconomic activity",
        ),
    ]


# ============================================================
# 12. COMMON MAP EXTENT
# ============================================================

xmin, ymin, xmax, ymax = gdf.total_bounds
dx = xmax - xmin
dy = ymax - ymin

MAP_XLIM = (
    xmin - 0.025 * dx,
    xmax + 0.030 * dx,
)

MAP_YLIM = (
    ymin - 0.045 * dy,
    ymax + 0.030 * dy,
)


# ============================================================
# 13. FIGURE / FOUR EQUAL PANELS
# ============================================================

# Physical size kept compact so text remains readable when inserted into Word.
fig = plt.figure(
    figsize=(8.30, 6.55),
    facecolor="white",
)

outer = GridSpec(
    2,
    2,
    figure=fig,
    width_ratios=[1, 1],
    height_ratios=[1, 1],
    left=0.025,
    right=0.992,
    bottom=0.025,
    top=0.988,
    wspace=0.055,
    hspace=0.055,
)

ax_a_frame = fig.add_subplot(outer[0, 0])
ax_b_frame = fig.add_subplot(outer[0, 1])
ax_c_frame = fig.add_subplot(outer[1, 0])
ax_d_frame = fig.add_subplot(outer[1, 1])

for frame in [ax_a_frame, ax_b_frame, ax_c_frame, ax_d_frame]:
    frame.set_xticks([])
    frame.set_yticks([])
    frame.patch.set_alpha(0)
    add_panel_border(frame)


# ============================================================
# 14. PANEL A — GLOBAL DIAGNOSTIC ATTRIBUTION
# ============================================================

ax_a_frame.text(
    0.018, 0.98, "a",
    transform=ax_a_frame.transAxes,
    ha="left", va="top",
    fontsize=13.5,
    fontweight="bold",
)

ax_a_frame.text(
    0.50, 0.975,
    "Global diagnostic attribution",
    transform=ax_a_frame.transAxes,
    ha="center", va="top",
    fontsize=11.1,
    fontweight="bold",
)

ax_a_frame.text(
    0.045, 0.83,
    "Focal module scores",
    transform=ax_a_frame.transAxes,
    ha="left", va="center",
    fontsize=9.0,
    fontweight="bold",
    color="#333333",
)

# The module legend is placed inside the blank area of panel a,
# so the main lollipop plot can be made taller.
# Lollipop axis and share axis are completely separated.
ax_a = ax_a_frame.inset_axes(
    [0.135, 0.345, 0.835, 0.455]
)

ax_share = ax_a_frame.inset_axes(
    [0.06, 0.018, 0.90, 0.165]
)

xmax_a = max(
    0.18,
    np.ceil(local["mean_abs_SHAP"].max() * 1.17 / 0.02) * 0.02,
)

ax_a.set_xlim(-0.050, xmax_a)
ax_a.set_ylim(0, 7.05)
ax_a.set_yticks([])
ax_a.set_xticks(np.arange(0, xmax_a + 0.001, 0.02))
ax_a.tick_params(
    axis="x",
    labelsize=8.2,
    length=2.8,
    width=0.55,
    pad=2,
)
ax_a.set_xlabel(
    "Mean |SHAP|",
    fontsize=9.4,
    labelpad=3,
)

y_values = np.linspace(6.05, 1.05, len(local))

for y, (_, row) in zip(y_values, local.iterrows()):
    value = float(row["mean_abs_SHAP"])
    predictor = str(row["predictor"])
    color = row["module_color"]

    # Predictor labels use the same module colors as the PCA figure.
    ax_a.text(
        -0.003,
        y,
        predictor,
        ha="right",
        va="center",
        fontsize=8.7,
        color=color,
    )

    ax_a.hlines(
        y,
        0,
        value,
        color=color,
        linewidth=1.65,
        zorder=2,
    )

    ax_a.scatter(
        value,
        y,
        s=30,
        color=color,
        edgecolor="white",
        linewidth=0.40,
        zorder=4,
    )

    ax_a.text(
        value + xmax_a * 0.010,
        y,
        f"{value:.3f}",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#222222",
    )

ax_a.vlines(
    0,
    0.72,
    6.40,
    color="#666666",
    linewidth=0.55,
)

for side in ["left", "right", "top"]:
    ax_a.spines[side].set_visible(False)
ax_a.spines["bottom"].set_color("#666666")

# legend inside the open blank area of panel a
ax_a.legend(
    handles=module_handles(),
    loc="upper right",
    bbox_to_anchor=(0.985, 0.43),
    frameon=False,
    ncol=1,
    fontsize=5.55,
    handlelength=1.18,
    handletextpad=0.34,
    labelspacing=0.32,
    borderaxespad=0.0,
)


# ------------------------------------------------------------
# Panel-a spatial-origin share
# ------------------------------------------------------------

ax_share.set_xlim(0, 1)
ax_share.set_ylim(0, 1)
ax_share.axis("off")

ax_share.text(
    0.00,
    0.98,
    "Spatial-origin share of total mean |SHAP|",
    transform=ax_share.transAxes,
    ha="left",
    va="top",
    fontsize=8.3,
)

# Compact origin key above the bar.
ax_share.text(
    0.00, 0.54, "Focal",
    transform=ax_share.transAxes,
    color=COLOR_LOCAL,
    fontsize=7.1,
    fontweight="bold",
)
ax_share.text(
    0.31, 0.54, "Neighborhood",
    transform=ax_share.transAxes,
    color=COLOR_NEIGHBOR,
    fontsize=7.1,
    fontweight="bold",
)
ax_share.text(
    0.72, 0.54, "Upstream",
    transform=ax_share.transAxes,
    color=COLOR_UPSTREAM,
    fontsize=7.1,
    fontweight="bold",
)

fractions = [
    pct_local / 100.0,
    pct_neighbor / 100.0,
    pct_upstream / 100.0,
]
origin_colors = [
    COLOR_LOCAL,
    COLOR_NEIGHBOR,
    COLOR_UPSTREAM,
]

bar_width = 0.98
bar_y = 0.04
bar_height = 0.24

starts = [
    0.0,
    bar_width * fractions[0],
    bar_width * (fractions[0] + fractions[1]),
]

for start, frac, color in zip(starts, fractions, origin_colors):
    ax_share.add_patch(
        Rectangle(
            (start, bar_y),
            bar_width * frac,
            bar_height,
            transform=ax_share.transAxes,
            facecolor=color,
            edgecolor="white",
            linewidth=0.60,
        )
    )

ax_share.text(
    starts[0] + bar_width * fractions[0] / 2,
    bar_y + bar_height / 2,
    f"{pct_local:.2f}%",
    transform=ax_share.transAxes,
    ha="center",
    va="center",
    color="white",
    fontsize=8.5,
    fontweight="bold",
)

ax_share.text(
    starts[1] + bar_width * fractions[1] / 2,
    bar_y + bar_height / 2,
    f"{pct_neighbor:.2f}%",
    transform=ax_share.transAxes,
    ha="center",
    va="center",
    color="white",
    fontsize=7.1,
    fontweight="bold",
)

ax_share.text(
    starts[2] + bar_width * fractions[2] / 2,
    bar_y + bar_height + 0.015,
    f"{pct_upstream:.2f}%",
    transform=ax_share.transAxes,
    ha="center",
    va="bottom",
    color=COLOR_UPSTREAM,
    fontsize=7.1,
    fontweight="bold",
)


# ============================================================
# 15. COMMON MAP AXES
# ============================================================

# The map uses only 70% of each panel width, leaving a dedicated right column
# for the thematic legend. This prevents all legend-title overflow.
MAP_BOX = [0.035, 0.13, 0.70, 0.75]

ax_b = ax_b_frame.inset_axes(MAP_BOX)
ax_c = ax_c_frame.inset_axes(MAP_BOX)
ax_d = ax_d_frame.inset_axes(MAP_BOX)


# ============================================================
# 16. PANEL B — LOCAL PRO_ECOS SIGNED SHAP
# ============================================================

signed_min = float(master["Pro_EcoS_SHAP"].min())
signed_max = float(master["Pro_EcoS_SHAP"].max())
signed_limit = (
    np.ceil(max(abs(signed_min), abs(signed_max)) / 0.05) * 0.05
)

norm_signed = TwoSlopeNorm(
    vmin=-signed_limit,
    vcenter=0,
    vmax=signed_limit,
)

gdf.plot(
    column="Pro_EcoS_SHAP",
    ax=ax_b,
    cmap=CMAP_SIGNED,
    norm=norm_signed,
    edgecolor="#454545",
    linewidth=0.36,
    zorder=1,
)

plot_rivers(ax_b)
ax_b.set_xlim(*MAP_XLIM)
ax_b.set_ylim(*MAP_YLIM)
ax_b.set_aspect("equal")
ax_b.axis("off")
add_scale_bar(ax_b)

ax_b_frame.text(
    0.018, 0.98, "b",
    transform=ax_b_frame.transAxes,
    ha="left", va="top",
    fontsize=13.5,
    fontweight="bold",
)

ax_b_frame.text(
    0.49, 0.975,
    "Focal Pro_EcoS signed SHAP",
    transform=ax_b_frame.transAxes,
    ha="center", va="top",
    fontsize=11.1,
    fontweight="bold",
)

add_north_arrow(ax_b_frame)

cax_b = ax_b_frame.inset_axes(
    [0.79, 0.355, 0.027, 0.27]
)

sm_b = mpl.cm.ScalarMappable(
    norm=norm_signed,
    cmap=CMAP_SIGNED,
)
sm_b.set_array([])

cb_b = plt.colorbar(sm_b, cax=cax_b)

ticks_b = [
    -signed_limit,
    -signed_limit / 2,
    0,
    signed_limit / 2,
    signed_limit,
]

cb_b.set_ticks(ticks_b)
cb_b.set_ticklabels(
    [
        f"{ticks_b[0]:.2f}",
        f"{ticks_b[1]:.2f}",
        "0",
        f"{ticks_b[3]:.2f}",
        f"{ticks_b[4]:.2f}",
    ]
)
cb_b.ax.tick_params(labelsize=7.0, length=2, pad=2)
cb_b.outline.set_visible(False)

ax_b_frame.text(
    0.765,
    0.645,
    "Signed SHAP\ncontribution",
    transform=ax_b_frame.transAxes,
    ha="left",
    va="bottom",
    fontsize=7.5,
)

add_river_legend(
    ax_b_frame,
    x=0.41,
    y=0.026,
    fontsize=6.6,
)


# ============================================================
# 17. PANEL C — NEIGHBORHOOD ATTRIBUTION
# ============================================================

NEIGH_BOUNDS = [0, 5, 10, 15, 20, 35]
norm_neigh = BoundaryNorm(
    NEIGH_BOUNDS,
    CMAP_NEIGH.N,
    clip=True,
)

gdf.plot(
    column="neighborhood_share_pct",
    ax=ax_c,
    cmap=CMAP_NEIGH,
    norm=norm_neigh,
    edgecolor="#454545",
    linewidth=0.36,
    zorder=1,
)

plot_rivers(ax_c)
ax_c.set_xlim(*MAP_XLIM)
ax_c.set_ylim(*MAP_YLIM)
ax_c.set_aspect("equal")
ax_c.axis("off")
add_scale_bar(ax_c)

ax_c_frame.text(
    0.018, 0.98, "c",
    transform=ax_c_frame.transAxes,
    ha="left", va="top",
    fontsize=13.5,
    fontweight="bold",
)

ax_c_frame.text(
    0.50, 0.975,
    "Neighborhood attribution",
    transform=ax_c_frame.transAxes,
    ha="center", va="top",
    fontsize=11.1,
    fontweight="bold",
)

add_north_arrow(ax_c_frame)

# Dedicated legend axis; title is deliberately wrapped to stay inside the panel.
leg_c = ax_c_frame.inset_axes(
    [0.742, 0.340, 0.205, 0.300]
)
leg_c.axis("off")

leg_c.text(
    0.00,
    1.01,
    "Neighborhood share\nof total |SHAP| (%)",
    ha="left",
    va="bottom",
    fontsize=7.00,
)

neigh_legend_items = [
    ("20–35", NEIGH_COLORS[4]),
    ("15–20", NEIGH_COLORS[3]),
    ("10–15", NEIGH_COLORS[2]),
    ("5–10", NEIGH_COLORS[1]),
    ("0–5", NEIGH_COLORS[0]),
]

for i, (label, color) in enumerate(neigh_legend_items):
    yy = 0.72 - i * 0.145

    leg_c.add_patch(
        Rectangle(
            (0.00, yy),
            0.15,
            0.095,
            facecolor=color,
            edgecolor="#CFCFCF",
            linewidth=0.20,
        )
    )

    leg_c.text(
        0.20,
        yy + 0.0475,
        label,
        ha="left",
        va="center",
        fontsize=6.95,
    )

add_river_legend(
    ax_c_frame,
    x=0.41,
    y=0.026,
    fontsize=6.5,
)


# ============================================================
# 18. PANEL D — UPSTREAM ATTRIBUTION
# ============================================================

headwater_mask = (
    gdf[HEADWATER_COL].astype(str).str.lower().eq("headwater")
    &
    (
        pd.to_numeric(
            gdf[UPSTREAM_N_COL],
            errors="coerce",
        ).fillna(0) == 0
    )
)

non_headwater = gdf[~headwater_mask].copy()
headwater = gdf[headwater_mask].copy()

UPSTREAM_BOUNDS = [0, 1, 2, 5, 10]
norm_upstream = BoundaryNorm(
    UPSTREAM_BOUNDS,
    CMAP_UPSTREAM.N,
    clip=True,
)

non_headwater.plot(
    column="upstream_share_pct",
    ax=ax_d,
    cmap=CMAP_UPSTREAM,
    norm=norm_upstream,
    edgecolor="#454545",
    linewidth=0.36,
    zorder=1,
)

# No upstream context != upstream contribution of zero
headwater.plot(
    ax=ax_d,
    color="#ECECEC",
    edgecolor="#454545",
    linewidth=0.36,
    zorder=1,
)

plot_rivers(ax_d)
ax_d.set_xlim(*MAP_XLIM)
ax_d.set_ylim(*MAP_YLIM)
ax_d.set_aspect("equal")
ax_d.axis("off")
add_scale_bar(ax_d)

ax_d_frame.text(
    0.018, 0.98, "d",
    transform=ax_d_frame.transAxes,
    ha="left", va="top",
    fontsize=13.5,
    fontweight="bold",
)

ax_d_frame.text(
    0.50, 0.975,
    "Upstream attribution",
    transform=ax_d_frame.transAxes,
    ha="center", va="top",
    fontsize=11.1,
    fontweight="bold",
)

add_north_arrow(ax_d_frame)

leg_d = ax_d_frame.inset_axes(
    [0.755, 0.300, 0.23, 0.340]
)
leg_d.axis("off")

leg_d.text(
    0.00,
    1.01,
    "Upstream share\nof total |SHAP| (%)",
    ha="left",
    va="bottom",
    fontsize=7.25,
)

upstream_legend_items = [
    ("≥5", UPSTREAM_COLORS[3]),
    ("2–5", UPSTREAM_COLORS[2]),
    ("1–2", UPSTREAM_COLORS[1]),
    ("0–1", UPSTREAM_COLORS[0]),
]

for i, (label, color) in enumerate(upstream_legend_items):
    yy = 0.78 - i * 0.17

    leg_d.add_patch(
        Rectangle(
            (0.00, yy),
            0.17,
            0.11,
            facecolor=color,
            edgecolor="#CFCFCF",
            linewidth=0.20,
        )
    )

    leg_d.text(
        0.23,
        yy + 0.055,
        label,
        ha="left",
        va="center",
        fontsize=7.2,
    )

leg_d.add_patch(
    Rectangle(
        (0.00, 0.05),
        0.17,
        0.11,
        facecolor="#ECECEC",
        edgecolor="#777777",
        linewidth=0.45,
    )
)

leg_d.text(
    0.23,
    0.105,
    "No upstream\ncontext",
    ha="left",
    va="center",
    fontsize=6.9,
)

add_river_legend(
    ax_d_frame,
    x=0.41,
    y=0.026,
    fontsize=6.6,
)


# ============================================================
# 19. SAVE
# ============================================================

PNG_FILE = OUTPUT_DIR / "Fig5_final_600dpi.png"
SVG_FILE = OUTPUT_DIR / "Fig5_final.svg"
PDF_FILE = OUTPUT_DIR / "Fig5_final.pdf"

print("[Fig5] Exporting PNG_FILE", flush=True)
fig.savefig(
    PNG_FILE,
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.02,
    facecolor="white",
)

print("[Fig5] Exporting SVG_FILE", flush=True)
fig.savefig(
    SVG_FILE,
    bbox_inches="tight",
    pad_inches=0.02,
    facecolor="white",
)

print("[Fig5] Exporting PDF_FILE", flush=True)
fig.savefig(
    PDF_FILE,
    bbox_inches="tight",
    pad_inches=0.02,
    facecolor="white",
)


# ============================================================
# 20. QA PRINT
# ============================================================

print("\n" + "=" * 76)
print("FIG. 5 SUBMISSION FINAL V9 COMPLETED")
print("=" * 76)

print("\nOutputs:")
print(PNG_FILE)
print(SVG_FILE)
print(PDF_FILE)

print("\nSpatial-origin share:")
print(f"Focal        = {pct_local:.4f}%")
print(f"Neighborhood = {pct_neighbor:.4f}%")
print(f"Upstream     = {pct_upstream:.4f}%")

print("\nNeighborhood attribution:")
print(f"Median = {gdf['neighborhood_share_pct'].median():.4f}%")
print(f"P90    = {gdf['neighborhood_share_pct'].quantile(0.90):.4f}%")
print(f"Max    = {gdf['neighborhood_share_pct'].max():.4f}%")

print("\nUpstream attribution — non-headwaters:")
print(f"N      = {len(non_headwater)}")
print(f"Median = {non_headwater['upstream_share_pct'].median():.4f}%")
print(f"P90    = {non_headwater['upstream_share_pct'].quantile(0.90):.4f}%")
print(f"Max    = {non_headwater['upstream_share_pct'].max():.4f}%")
print(f"Headwaters / no upstream context = {len(headwater)}")

plt.close(fig)
