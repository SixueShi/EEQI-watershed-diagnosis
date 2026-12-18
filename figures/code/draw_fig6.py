# -*- coding: utf-8 -*-
"""Fig. 6 — final R11 reference. Historical six-panel layout; C_Sin, C_Sto, ES_PD, PS_AI, ES_LPI, PS_LPI; shared signed SHAP scale [-0.30, 0.30]. Input/output paths supplied by run_R12A.py."""

from pathlib import Path
import zipfile
import shutil
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd

import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap,
    TwoSlopeNorm
)
from matplotlib.cm import ScalarMappable
from matplotlib.collections import (
    PatchCollection,
    LineCollection
)
from matplotlib.patches import (
    Polygon as MplPolygon
)
from matplotlib.lines import Line2D

from shapely.geometry import (
    Polygon,
    MultiPolygon,
    LineString,
    MultiLineString,
    GeometryCollection
)




# ============================================================
# 1. PATHS
# ============================================================

import os
EXTRACT_DIR = Path(os.environ["EEQI_FIG_INPUT"])
STATIC_DIR = Path(os.environ["EEQI_FIG_STATIC"])
OUT_DIR = Path(os.environ["EEQI_FIG_OUTPUT"])

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. FINAL PHYSICAL SIZE
# ============================================================

MM_TO_INCH = 1.0 / 25.4

FIG_WIDTH_MM = 180.0
FIG_HEIGHT_MM = 122.0

FIG_WIDTH_IN = FIG_WIDTH_MM * MM_TO_INCH
FIG_HEIGHT_IN = FIG_HEIGHT_MM * MM_TO_INCH

OUTPUT_DPI = 600


# ============================================================
# 3. SHAP SCALE
# ============================================================

VMIN = -0.30
VCENTER = 0.0
VMAX = 0.30


# ============================================================
# 4. CARTOGRAPHIC STYLE
# ============================================================

BACKGROUND = "white"

# ------------------------------------------------------------
# Subwatershed boundaries
# ------------------------------------------------------------

BASIN_EDGE_COLOR = "#8B969C"
BASIN_EDGE_WIDTH = 0.38

# ------------------------------------------------------------
# Rivers
# ------------------------------------------------------------

RIVER_LINEWIDTH = 0.95
LEGEND_RIVER_LINEWIDTH = 1.80

# ------------------------------------------------------------
# Map margins
# ------------------------------------------------------------

MAP_MARGIN_X = 0.030
MAP_MARGIN_Y = 0.062


# ============================================================
# 5. TYPOGRAPHY / VECTOR SETTINGS
# ============================================================

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 8.0
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["figure.facecolor"] = BACKGROUND
mpl.rcParams["savefig.facecolor"] = BACKGROUND
mpl.rcParams["axes.linewidth"] = 0.7
mpl.rcParams["path.snap"] = True


# ============================================================
# 6. PANEL DEFINITIONS
# ============================================================

PANELS = [
    ("a", "C_Sin",       "C_Sin_SHAP"),
    ("b", "C_Sto",       "C_Sto_SHAP"),
    ("c", "ES_PD",       "ES_PD_SHAP"),
    ("d", "PS_AI",       "PS_AI_SHAP"),
    ("e", "ES_LPI",       "ES_LPI_SHAP"),
    ("f", "PS_LPI",     "PS_LPI_SHAP"),
]


# ============================================================
# 7. EXTRACT HANDOFF PACKAGE
# ============================================================

def extract_handoff():
    return

# ============================================================
# 8. LOAD FORMAL DATA
# ============================================================

def load_data():

    print("[2/7] Reading formal spatial and SHAP data...")

    shap_file = EXTRACT_DIR / "Fig6_signed_SHAP_6indicators.csv"
    basin_file = STATIC_DIR / "subwatersheds.gpkg"
    river_file = STATIC_DIR / "major_rivers.gpkg"
    river_style_file = EXTRACT_DIR / "Fig6_river_style_lookup.csv"

    shap_df = pd.read_csv(shap_file)
    basins = gpd.read_file(basin_file)[["HydroID","geometry"]].to_crs("EPSG:32651")
    rivers = gpd.read_file(river_file).to_crs("EPSG:32651")
    river_style = pd.read_csv(river_style_file)

    basins["HydroID"] = pd.to_numeric(
        basins["HydroID"],
        errors="raise"
    ).astype(int)

    shap_df["HydroID"] = pd.to_numeric(
        shap_df["HydroID"],
        errors="raise"
    ).astype(int)

    if len(basins) != 187:
        raise ValueError(
            f"Expected 187 subwatersheds, found {len(basins)}."
        )

    if len(shap_df) != 187:
        raise ValueError(
            f"Expected 187 SHAP records, found {len(shap_df)}."
        )

    if basins["HydroID"].duplicated().any():
        raise ValueError("Duplicate HydroID in polygons.")

    if shap_df["HydroID"].duplicated().any():
        raise ValueError("Duplicate HydroID in SHAP table.")

    basin_ids = set(basins["HydroID"])
    shap_ids = set(shap_df["HydroID"])

    if basin_ids != shap_ids:
        raise ValueError(
            "HydroID mismatch between polygon and SHAP data."
        )

    join_fields = [
        "HydroID",
        "EEQI",
        "C_Sin_SHAP",
        "C_Sto_SHAP",
        "ES_PD_SHAP",
        "PS_AI_SHAP",
        "ES_LPI_SHAP",
        "PS_LPI_SHAP",
    ]

    basins = basins.merge(
        shap_df[join_fields],
        on="HydroID",
        how="left",
        validate="one_to_one"
    )

    shap_fields = [panel[2] for panel in PANELS]

    missing_total = (
        basins[shap_fields]
        .isna()
        .sum()
        .sum()
    )

    if missing_total > 0:
        raise ValueError("Missing SHAP values after join.")

    if basins.crs is None:
        raise ValueError("Subwatershed CRS is missing.")

    if rivers.crs is None:
        raise ValueError("River CRS is missing.")

    rivers_plot = rivers.to_crs(basins.crs)

    print(f"      Subwatersheds : {len(basins)}")
    print(f"      SHAP records   : {len(shap_df)}")
    print(f"      River features : {len(rivers_plot)}")

    return basins, rivers_plot, river_style


# ============================================================
# 9. SHAP COLORMAP
# ============================================================

def create_shap_colormap():

    colors = [
        (0.00, "#3278B3"),
        (0.18, "#76A8C9"),
        (0.38, "#CFDEE5"),
        (0.50, "#F7F7F3"),
        (0.62, "#F6D8B4"),
        (0.80, "#F29A56"),
        (1.00, "#C95A34"),
    ]

    return LinearSegmentedColormap.from_list(
        "signed_shap_final_locked_v2",
        colors,
        N=256
    )


CMAP = create_shap_colormap()

NORM = TwoSlopeNorm(
    vmin=VMIN,
    vcenter=VCENTER,
    vmax=VMAX
)


# ============================================================
# 10. POLYGON GEOMETRY CACHE
# ============================================================

from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from shapely.geometry.polygon import orient

def geometry_to_polygon_arrays(geometry):
    """Return compound paths with exterior CCW and interior CW rings."""
    paths = []
    if geometry is None or geometry.is_empty:
        return paths
    if isinstance(geometry, Polygon):
        poly=orient(geometry, sign=1.0)
        ring_paths=[]
        for ring in (poly.exterior, *poly.interiors):
            coords=np.asarray(ring.coords)
            if len(coords)<4:
                continue
            codes=np.full(len(coords), MplPath.LINETO, dtype=np.uint8)
            codes[0]=MplPath.MOVETO
            codes[-1]=MplPath.CLOSEPOLY
            ring_paths.append(MplPath(coords,codes))
        if ring_paths:
            paths.append(MplPath.make_compound_path(*ring_paths))
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for geom in geometry.geoms:
            paths.extend(geometry_to_polygon_arrays(geom))
    return paths

def build_polygon_cache(basins):

    print("[3/7] Preparing polygon cache...")

    polygon_arrays = []
    polygon_hydro_ids = []

    for _, row in basins.iterrows():

        arrays = geometry_to_polygon_arrays(row.geometry)

        for coords in arrays:
            polygon_arrays.append(coords)
            polygon_hydro_ids.append(int(row["HydroID"]))

    polygon_hydro_ids = np.asarray(
        polygon_hydro_ids,
        dtype=int
    )

    print(f"      Polygon parts : {len(polygon_arrays)}")

    return polygon_arrays, polygon_hydro_ids


# ============================================================
# 11. RIVER GEOMETRY CACHE
# ============================================================

def geometry_to_line_arrays(geometry):

    lines = []

    if geometry is None or geometry.is_empty:
        return lines

    if isinstance(geometry, LineString):
        coords = np.asarray(geometry.coords)
        if len(coords) >= 2:
            lines.append(coords)

    elif isinstance(geometry, MultiLineString):
        for line in geometry.geoms:
            coords = np.asarray(line.coords)
            if len(coords) >= 2:
                lines.append(coords)

    elif isinstance(geometry, GeometryCollection):
        for geom in geometry.geoms:
            lines.extend(
                geometry_to_line_arrays(geom)
            )

    return lines


def build_river_cache(rivers, river_style):

    print("[4/7] Preparing major-river cache...")

    style_lookup = {}

    for _, row in river_style.iterrows():

        river_id = int(row["source_value"])

        style_lookup[river_id] = {
            "name": str(row["display_name"]),
            "color": str(row["current_formal_color"]),
        }

    source_ids = pd.to_numeric(
        rivers["source_RIVER1_ID"],
        errors="coerce"
    )

    result = []

    for river_id, style in style_lookup.items():

        subset = rivers[source_ids == river_id]

        segments = []

        for geom in subset.geometry:
            segments.extend(
                geometry_to_line_arrays(geom)
            )

        if segments:
            result.append({
                "river_id": river_id,
                "name": style["name"],
                "color": style["color"],
                "segments": segments,
            })

    return result


# ============================================================
# 12. NORTH ARROW
# ============================================================

def add_north_arrow(
    ax,
    x=0.945,
    y=0.935,
    height=0.078
):

    width = height * 0.34

    outer = MplPolygon(
        [
            (x, y),
            (x - width / 2, y - height),
            (x, y - height * 0.68),
            (x + width / 2, y - height),
        ],
        closed=True,
        transform=ax.transAxes,
        facecolor="black",
        edgecolor="black",
        linewidth=0.60,
        clip_on=False,
        zorder=30
    )
    ax.add_patch(outer)

    inner = MplPolygon(
        [
            (x, y),
            (x, y - height * 0.68),
            (x + width / 2, y - height),
        ],
        closed=True,
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="black",
        linewidth=0.46,
        clip_on=False,
        zorder=31
    )
    ax.add_patch(inner)

    ax.text(
        x,
        y + 0.022,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#111111",
        zorder=32
    )


# ============================================================
# 13. SCALE BAR — FINAL OPTIMIZED VERSION
# ============================================================

def add_scale_bar(
    ax,
    total_km=100,
    x_frac=0.022,
    y_frac=0.003
):
    """
    Final scale-bar design.

             0       25       50              100 km
             |        |        |                  |
             --------------------------------------
    """

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    map_width = xmax - xmin
    map_height = ymax - ymin

    x0 = xmin + x_frac * map_width
    y0 = ymin + y_frac * map_height

    total_length = total_km * 1000.0

    km_values = [0, 25, 50, 100]

    x_positions = [
        x0 + km * 1000.0
        for km in km_values
    ]

    line_width = 0.72
    tick_height = map_height * 0.011
    text_gap = map_height * 0.0055

    ax.plot(
        [x0, x0 + total_length],
        [y0, y0],
        color="black",
        linewidth=line_width,
        solid_capstyle="butt",
        clip_on=False,
        zorder=40
    )

    for xp in x_positions:
        ax.plot(
            [xp, xp],
            [y0, y0 + tick_height],
            color="black",
            linewidth=line_width,
            solid_capstyle="butt",
            clip_on=False,
            zorder=41
        )

    numeric_labels = [
        ("0", 0),
        ("50", 2),
    ]

    for label, idx in numeric_labels:
        ax.text(
            x_positions[idx],
            y0 + tick_height + text_gap,
            label,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#111111",
            clip_on=False,
            zorder=42
        )

    ax.text(
        x_positions[3] + map_width * 0.006,
        y0 + tick_height + text_gap,
        "100 km",
        ha="left",
        va="bottom",
        fontsize=6.8,
        color="#111111",
        clip_on=False,
        zorder=42
    )


# ============================================================
# 14. DRAW MAP PANEL
# ============================================================

def draw_panel(
    ax,
    basins,
    polygon_arrays,
    polygon_hydro_ids,
    river_cache,
    shap_field,
    panel_letter,
    panel_title,
    extent
):

    value_lookup = dict(
        zip(
            basins["HydroID"].astype(int),
            basins[shap_field].astype(float)
        )
    )

    values = np.asarray(
        [
            value_lookup[int(hid)]
            for hid in polygon_hydro_ids
        ],
        dtype=float
    )

    patches = [
        PathPatch(coords)
        for coords in polygon_arrays
    ]

    collection = PatchCollection(
        patches,
        cmap=CMAP,
        norm=NORM,
        edgecolor=BASIN_EDGE_COLOR,
        linewidth=BASIN_EDGE_WIDTH,
        antialiased=True,
        zorder=2
    )

    collection.set_array(values)
    ax.add_collection(collection)

    for river in river_cache:

        river_collection = LineCollection(
            river["segments"],
            colors=river["color"],
            linewidths=RIVER_LINEWIDTH,
            capstyle="round",
            joinstyle="round",
            antialiased=True,
            zorder=10
        )

        ax.add_collection(river_collection)

    xmin, xmax, ymin, ymax = extent

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(BACKGROUND)
    ax.axis("off")

    ax.text(
        0.012,
        0.988,
        f"({panel_letter})  {panel_title}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#111111",
        zorder=50
    )


# ============================================================
# 15. RIVER LEGEND
# ============================================================

def create_river_legend_handles(river_style):

    desired_order = [
        "Daliao River",
        "Taizi River",
        "Liao River",
        "Hun River"
    ]

    color_dict = {}

    for _, row in river_style.iterrows():

        river_name = str(row["display_name"])
        river_color = str(row["current_formal_color"])

        color_dict[river_name] = river_color

    handles = []

    for river_name in desired_order:
        if river_name not in color_dict:
            continue

        handles.append(
            Line2D(
                [0], [0],
                color=color_dict[river_name],
                linewidth=LEGEND_RIVER_LINEWIDTH,
                solid_capstyle="round",
                label=river_name
            )
        )

    return handles


# ============================================================
# 16. MAIN FIGURE
# ============================================================

def make_figure():

    extract_handoff()

    basins, rivers, river_style = load_data()
    polygon_arrays, polygon_hydro_ids = build_polygon_cache(basins)
    river_cache = build_river_cache(rivers, river_style)

    print("[5/7] Calculating common map extent...")

    minx, miny, maxx, maxy = basins.total_bounds

    map_width = maxx - minx
    map_height = maxy - miny

    extent = (
        minx - map_width * MAP_MARGIN_X,
        maxx + map_width * MAP_MARGIN_X,
        miny - map_height * MAP_MARGIN_Y,
        maxy + map_height * MAP_MARGIN_Y
    )

    print("\nREAL signed SHAP ranges:")

    for _, _, field in PANELS:
        values = basins[field].astype(float)
        print(
            f"  {field:12s}"
            f" min={values.min(): .6f}"
            f" max={values.max(): .6f}"
            f" mean={values.mean(): .6f}"
        )

    print("\n[6/7] Drawing final locked Fig. 6...")

    fig = plt.figure(
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        facecolor=BACKGROUND
    )

    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        left=0.018,
        right=0.988,
        top=0.982,
        bottom=0.208,
        wspace=0.026,
        hspace=0.035
    )

    axes = []

    for row in range(2):
        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            axes.append(ax)

    for i, (panel_letter, panel_title, shap_field) in enumerate(PANELS):
        draw_panel(
            ax=axes[i],
            basins=basins,
            polygon_arrays=polygon_arrays,
            polygon_hydro_ids=polygon_hydro_ids,
            river_cache=river_cache,
            shap_field=shap_field,
            panel_letter=panel_letter,
            panel_title=panel_title,
            extent=extent
        )

    add_north_arrow(
        axes[2],
        x=0.945,
        y=0.935,
        height=0.078
    )

    add_scale_bar(
        axes[3],
        total_km=100,
        x_frac=0.022,
        y_frac=0.003
    )

    # ========================================================
    # RIVER LEGEND — LOWERED
    # ========================================================

    river_handles = create_river_legend_handles(river_style)

    river_legend = fig.legend(
        handles=river_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.115),
        ncol=4,
        frameon=False,
        fontsize=6.9,
        handlelength=2.1,
        handletextpad=0.45,
        columnspacing=1.35,
        labelspacing=0.25,
        borderaxespad=0.0
    )

    for line in river_legend.get_lines():
        line.set_linewidth(LEGEND_RIVER_LINEWIDTH)

    # ========================================================
    # SHARED COLORBAR — RAISED
    # ========================================================

    cax = fig.add_axes(
        [
            0.270,   # left
            0.062,   # bottom
            0.460,   # width
            0.025    # height
        ]
    )

    scalar_map = ScalarMappable(
        norm=NORM,
        cmap=CMAP
    )
    scalar_map.set_array([])

    cbar = fig.colorbar(
        scalar_map,
        cax=cax,
        orientation="horizontal"
    )

    ticks = [-.30,-.20,-.10,0,.10,.20,.30]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(["−0.30","−0.20","−0.10","0","0.10","0.20","0.30"])

    cbar.ax.tick_params(
        axis="x",
        labelsize=7.0,
        length=3.0,
        width=0.70,
        pad=2.2,
        direction="out"
    )

    cbar.outline.set_linewidth(0.70)
    cbar.outline.set_edgecolor("#333333")

    cbar.set_label(
        "Signed SHAP contribution",
        fontsize=8.0,
        labelpad=3.8
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    png_file = OUT_DIR / "Fig6_final_600dpi.png"
    tif_file = OUT_DIR / "Fig6_final_600dpi.tif"
    svg_file = OUT_DIR / "Fig6_final_WORD.svg"
    pdf_file = OUT_DIR / "Fig6_final_vector.pdf"

    print("[7/7] Exporting...")

    print("[Fig6] Exporting png_file", flush=True)
    fig.savefig(
        png_file,
        dpi=OUTPUT_DPI,
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=BACKGROUND,
        edgecolor="none"
    )

    print("[Fig6] Exporting svg_file", flush=True)
    fig.savefig(
        svg_file,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=BACKGROUND,
        edgecolor="none"
    )

    print("[Fig6] Exporting pdf_file", flush=True)
    fig.savefig(
        pdf_file,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=BACKGROUND,
        edgecolor="none"
    )

    plt.close(fig)

    print("\n" + "=" * 76)
    print("FIG. 6 FINAL LOCKED VERSION COMPLETE")
    print("=" * 76)

    print(f"\nFinal size:\n  {FIG_WIDTH_MM:.0f} mm × {FIG_HEIGHT_MM:.0f} mm")

    print("\nFinal graphic settings:")
    print(f"  Basin boundary width : {BASIN_EDGE_WIDTH}")
    print(f"  Map river width      : {RIVER_LINEWIDTH}")
    print(f"  Legend river width   : {LEGEND_RIVER_LINEWIDTH}")
    print("  Panel title          : 8.8 pt bold")
    print("  Scale-bar labels     : 6.8 pt")
    print("  River legend         : 6.9 pt")
    print("  Colorbar ticks       : 7.0 pt")
    print("  Colorbar label       : 8.0 pt")

    print("\nLegend/colorbar spacing:")
    print("  River legend anchor  : (0.50, 0.115)")
    print("  Colorbar bottom      : 0.062")

    print("\nFiles:")
    print(f"\nPNG:\n{png_file}")
    print("Figure TIFF deferred to independent writer")
    print(f"\nSVG for Word:\n{svg_file}")
    print(f"\nPDF:\n{pdf_file}")

    print("\nRecommended Word file:")
    print("  Fig6_final_WORD.svg")
    print("=" * 76)


# ============================================================
# 17. RUN
# ============================================================

if __name__ == "__main__":
    make_figure()