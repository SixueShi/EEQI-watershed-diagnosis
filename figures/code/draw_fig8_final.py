# -*- coding: utf-8 -*-
"""R12C final Fig. 8; derived from verified historical V49.7.13 geometry renderer.
All quantitative fields are joined anew by HydroID from the approved reference.
Four platform heights encode mean EEQI rank only; not to scale.
"""

from __future__ import annotations

import io
import math
import os
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from shapely import make_valid
from shapely.affinity import translate
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import triangulate

warnings.filterwarnings("ignore")

# =============================================================================
# 1. PATHS
# =============================================================================
INPUT_DIR = Path(os.environ["FIG8_INPUT_DIR"])
GEOM_DIR = Path(os.environ["FIG8_GEOM_DIR"])
V43_GPKG = GEOM_DIR / "Fig8_AB_display_units_V43.gpkg"
RIVER_GPKG = GEOM_DIR / "rivers.shp"
H136_PARTITION_GPKG = GEOM_DIR / "HydroID136_display_full_partition_V44_1.gpkg"
INDICATOR_ROOT = INPUT_DIR
OUT_DIR = Path(os.environ["FIG8_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=False)


DPI = int(os.environ.get("FIG8_DPI", "500"))
COMPOSITOR_DPI = int(os.environ.get("FIG8_COMPOSITOR_DPI", "420"))
RENDER_SIMPLIFY_M = float(os.environ.get("FIG8_RENDER_SIMPLIFY_M", "120"))
SAVE_VECTOR = os.environ.get("FIG8_SAVE_VECTOR", "1").strip().lower() not in {"0", "false", "no"}
STEP1_ONLY = os.environ.get("FIG8_STEP1_ONLY", "0").strip().lower() not in {"0", "false", "no"}

# =============================================================================
# 2. STYLE
# =============================================================================
fonts = {f.name for f in mpl.font_manager.fontManager.ttflist}
mpl.rcParams["font.family"] = "Arial" if "Arial" in fonts else "DejaVu Sans"
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["figure.facecolor"] = "white"
mpl.rcParams["savefig.facecolor"] = "white"
mpl.rcParams.update({
    # V49.7.13 enlarged top-map layout:
    # enlarge all annotation/axis/legend text while leaving a-c map rendering,
    # crop_pad, camera, exploded geometry, and panel_size COMPLETELY unchanged.
    "font.size": 13.0,
    "axes.titlesize": 15.4,
    "axes.labelsize": 13.0,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 9.8,
})

# One explicit hierarchy keeps same-level text identical across panels.
PANEL_TITLE_FONTSIZE = 15.4       # a-f panel titles: exactly the same level
MAP_CALLOUT_FONTSIZE = 11.8       # four ECR module callouts, all on panel b
LEGEND_TITLE_FONTSIZE = 11.8
LEGEND_FONTSIZE = 11.0
COLORBAR_LABEL_FONTSIZE = 11.0
COLORBAR_TICK_FONTSIZE = 10.0
N_COUNT_FONTSIZE = 10.5
NAV_N_FONTSIZE = 10.8
NAV_SCALE_FONTSIZE = 9.4
INSET_TITLE_FONTSIZE = 9.0
INSET_TICK_FONTSIZE = 8.8
INSET_TEXT_FONTSIZE = 8.6
INSET_LEGEND_FONTSIZE = 8.5
PANEL_F_LEGEND_FONTSIZE = 11.3
BAR_XTICK_FONTSIZE = 9.2
BAR_XTICK_LINESPACING = 0.92
BAR_XTICK_PAD = 2.5
TOP_MAP_CROP_PAD = 12

FIGSIZE = (20.2, 14.0)
CB_VMIN, CB_VMAX = 0.000, 0.075

# =============================================================================
# 3. SCIENTIFIC / STRUCTURAL PALETTES
# =============================================================================
CONSTRAINT_ORDER = [
    "Landscape configuration",
    "Ecological functioning",
    "Environmental quality",
    "Socioeconomic activity",
    "Cross-boundary",
    "Undefined",
]
CONSTRAINT_DISPLAY = {
    "Landscape configuration": "Landscape configuration",
    "Ecological functioning": "Ecological functioning",
    "Environmental quality": "Environmental quality",
    "Socioeconomic activity": "Socioeconomic activity",
    "Cross-boundary": "Cross-boundary spatial context",
    "Undefined": "Undefined",
}
CONSTRAINT_COLORS = {
    "Landscape configuration": "#2A9D8F",
    "Ecological functioning": "#4C78A8",
    "Environmental quality": "#D28C2D",
    "Socioeconomic activity": "#C75D3A",
    "Cross-boundary": "#8C6BB1",
    "Undefined": "#CFCFCF",
}

ECR_ORDER = [
    "Water-source conservation",
    "Soil and water conservation",
    "Biodiversity conservation",
    "Windbreak and sand fixation",
]
STRUCTURE_ORDER = ECR_ORDER + ["Non-ECR"]
CD_ORDER = ECR_ORDER + ["Non-ECR"]
ECR_DISPLAY = {
    "Water-source conservation": "Water source\nconservation",
    "Soil and water conservation": "Soil and water\nconservation",
    "Biodiversity conservation": "Biodiversity\nconservation",
    "Windbreak and sand fixation": "Windbreak and\nsand fixation",
    "Non-ECR": "Non-ECR",
}
ECR_CONTEXT_COLORS = {
    "Water-source conservation": "#37517E",
    "Soil and water conservation": "#4C9850",
    "Biodiversity conservation": "#8A0C29",
    "Windbreak and sand fixation": "#866E57",
    "Non-ECR": "#7D838A",
}
CB_CMAP = LinearSegmentedColormap.from_list(
    "cb_teal",
    ["#F4F8F8", "#D5EAE8", "#A0D4D0", "#62B7B0", "#2B958D", "#0F716B"],
)

# Independent focal-indicator diagnostic map.  These colours and the grouping
# reproduce the QA-passed Codex handoff: labels with frequency >= 2 are shown
# individually; the three singleton labels are pooled as Other indicators.
INDICATOR_ORDER = []  # computed from accepted SHAP frequencies

INDICATOR_COLORS = {
    "C_Sin": "#1F77B4",
    "C_Sto": "#F28E2B",
    "ES_ED": "#59A14F",
    "ES_PD": "#E15759",
    "As": "#B07AA1",
    "ES_IJI": "#499894",
    "WY": "#9C755F",
    "GDPD": "#EDC948",
    "LS_LPI": "#FF9DA7",
    "Ni": "#D6B53F",
    "landscape_ED": "#6764A8",
    "Other indicators": "#948F8D",
}
INDICATOR_COL = "_dominant_negative_indicator"
INDICATOR_GROUP_COL = "_dominant_indicator_group"


RIVER_ORDER = ["Daliao River", "Taizi River", "Liao River", "Hun River"]
RIVER_COLORS = {
    "Daliao River": "#E31A1C",
    "Taizi River": "#FF7F0E",
    "Liao River": "#0756A6",
    "Hun River": "#C85BE4",
}
RIVER_LW = {
    "Daliao River": 1.55,
    "Taizi River": 1.35,
    "Liao River": 1.65,
    "Hun River": 1.45,
}
RIVER_HALO_LW = 2.65
RIVER_HALO_COLOR = "#FFFFFF"

# =============================================================================
# 4. FIELDS / LOCKS
# =============================================================================
DISPLAY_CONTEXT_COL = "display_context_v43"
DISPLAY_UNIT_COL = "display_unit_id_v43"
FORMAL_CONTEXT_COL = "final_conservation_context"
HYDRO_COL = "HydroID"
EEQI_FIELD = "EEQI_min_max"
CONSTRAINT_COL = "dominant_constraint_class"
ABS_SHAP_COL = "absolute_cross_boundary_negative_SHAP"
REL_SHARE_COL = "relative_cross_boundary_share"
NEIGHBOR_NEG_COL = "neighborhood_negative"
UPSTREAM_NEG_COL = "upstream_negative"
HAS_UPSTREAM_COL = "has_upstream_support"



LOCKED_FORMAL_COUNTS = {
    "Water-source conservation": 49,
    "Soil and water conservation": 81,
    "Biodiversity conservation": 26,
    "Windbreak and sand fixation": 15,
    "Non-ECR": 16,
}

# V49.7.5 refined lock: cartographic heights preserve only the audited mean-EEQI order.
# They are intentionally NOT proportional to mean EEQI. Relative order is kept, but
# all four physical plateaus are slimmed; soil-and-water remains the thinnest layer.


Z_VISUAL_SCALE = float(os.environ.get("FIG8_Z_VISUAL_SCALE", "2.40"))
CONTEXT_Z: dict[str, float] = {}

NON_ECR_HOST_OVERRIDE = {
    4: "Windbreak and sand fixation",
    14: "Windbreak and sand fixation",
}

# =============================================================================
# 5. TRUE-3D CAMERA / RENDER — V49.7.4 FINAL LOCK
#    Observer direction: south-southeast/front side looking toward north-northwest.
#    Compared with the earlier south-view versions, the camera stays in the same general
#    south-side viewing direction and moderate top-down angle, but the plateau heights
#    are globally slimmed so the top-face thematic information remains easier to read
#    while the height order remains visually explicit:
#    The order is recalculated from the accepted reference.
#
#    Recommended balance:
#      elev = 50°   -> more top-down than V49.7.2, but still clearly oblique
#      azim = -82°  -> close to the user's south-side viewing arrow
#      z aspect = 0.58 and scale = 3.05 -> compensates for the higher camera so
#                                          the four height levels remain legible
# =============================================================================
VIEW_ELEV = float(os.environ.get("FIG8_VIEW_ELEV", "68"))
VIEW_AZIM = float(os.environ.get("FIG8_VIEW_AZIM", "-50"))
if not (np.isclose(VIEW_ELEV, 68.0) and np.isclose(VIEW_AZIM, -50.0)):
    raise RuntimeError("Fig. 8 final navigation layout lock requires VIEW_ELEV=68 and VIEW_AZIM=-50")
BOX_ASPECT = (1.0, 0.95, float(os.environ.get("FIG8_BOX_Z_ASPECT", "0.50")))
PROJ_TYPE = "ortho"

TOP_EPS = 0.20
TOP_INTERNAL_EDGE = "#F7F7F7"
TOP_INTERNAL_LW = 0.18
PLATEAU_TOP_EDGE_LW = 1.00
PLATEAU_TOP_EDGE_FACTOR = 0.65
PLATEAU_SIDE_EDGE_LW = 0.20
NON_ECR_OUTLINE_LW = 0.82
NON_ECR_OUTLINE_ALPHA = 0.96

# Highest cartographic hierarchy: total watershed silhouette.
BASIN_OUTLINE_LW = 0.52
BASIN_OUTLINE_COLOR = "#9AA0A6"
BASIN_OUTLINE_ALPHA = 0.70
BASIN_OUTLINE_Z_EPS = 0.30
SIDE_EDGE_LW = 0.08
SIDE_ALPHA = 0.94
# Fragment-depth compositing uses a deliberately lighter wall treatment. The
# wall raster is an occluder, not a second thematic layer: retaining modest
# translucency keeps visible scientific top faces as the first visual read.
OCCLUSION_WALL_ALPHA = 0.56
OCCLUSION_WALL_EDGE_LW = float(os.environ.get("FIG8_OCCLUSION_WALL_EDGE_LW", "0.08"))

# V49.5.4: sidewall-only white vertical ribs.
# They are drawn exclusively from z=0 to the plateau top along the exterior wall,
# never across the scientific top face. This makes the extrusion read immediately
# as a vertical wall rather than as another planar polygon.
SIDE_RIB_ENABLED = False
SIDE_RIB_COLOR = os.environ.get("FIG8_SIDE_RIB_COLOR", "#FFFFFF")
SIDE_RIB_LW = float(os.environ.get("FIG8_SIDE_RIB_LW", "0.20"))
SIDE_RIB_ALPHA = float(os.environ.get("FIG8_SIDE_RIB_ALPHA", "0.42"))
SIDE_RIB_SPACING_M = float(os.environ.get("FIG8_SIDE_RIB_SPACING_M", "5200"))
SIDE_RIB_MIN_PER_PART = int(os.environ.get("FIG8_SIDE_RIB_MIN_PER_PART", "5"))
SIDE_RIB_MAX_PER_PART = int(os.environ.get("FIG8_SIDE_RIB_MAX_PER_PART", "42"))
SIDE_RIB_TOP_GAP = float(os.environ.get("FIG8_SIDE_RIB_TOP_GAP", "0.12"))
SIDE_RIB_BOTTOM_GAP = float(os.environ.get("FIG8_SIDE_RIB_BOTTOM_GAP", "0.08"))

STRUCTURE_TOP_ALPHA = 0.95
RIVER_Z_EPS = 1.10
SHADOW_ALPHA = 0.018
SHADOW_SHIFT_X = 13500.0
SHADOW_SHIFT_Y = -19000.0

# -----------------------------------------------------------------------------
# V49.1 adaptive-clearance four-dissolve True-3D separation
# -----------------------------------------------------------------------------
# This is CARTOGRAPHIC ONLY. It does not alter formal assignment, EEQI, SHAP,
# dominant constraint class, or panels c/d. Non-ECR display units inherit the
# movement of their already assigned ECR height host.
EXPLODE_ENABLED = os.environ.get("FIG8_EXPLODE_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
EXPLODE_STEP_REL = float(os.environ.get("FIG8_EXPLODE_STEP_REL", "0.0005"))
EXPLODE_MAX_REL = float(os.environ.get("FIG8_EXPLODE_MAX_REL", "0.0400"))
TARGET_GAP_REL = float(os.environ.get("FIG8_TARGET_GAP_REL", "0.0140"))
ORIGINAL_CONTACT_REL = float(os.environ.get("FIG8_ORIGINAL_CONTACT_REL", "0.0025"))

# V49.1: four deliberately oblique separation directions.  These are
# cartographic display directions only; no scientific geometry or statistics
# are changed.  Degrees are measured counter-clockwise from +X.
EXPLODE_DIRECTION_DEG = {
    "Water-source conservation": 11.0,
    "Soil and water conservation": -88.0,
    "Biodiversity conservation": 214.0,
    "Windbreak and sand fixation": 150.0,
}

# Different translation multipliers are intentional: the two deeply interlocked
# modules are allowed to move farther, while Soil-and-water acts as the lower
# visual anchor.  Only the smallest globally sufficient base displacement is used.
EXPLODE_MULTIPLIER = {
    "Water-source conservation": 1.90,
    "Soil and water conservation": 1.45,
    "Biodiversity conservation": 1.34,
    "Windbreak and sand fixation": 1.16,
}

# Pair-specific target clearances.  The Water-source / Soil-and-water pair is
# intentionally given the largest cartographic clearance because it remained
# visually interlocked in V49.3.  These values are DISPLAY ONLY.
PAIR_TARGET_GAP_REL = {
    frozenset(("Water-source conservation", "Soil and water conservation")): 0.0235,
    frozenset(("Water-source conservation", "Biodiversity conservation")): 0.0140,
    frozenset(("Water-source conservation", "Windbreak and sand fixation")): 0.0140,
    frozenset(("Soil and water conservation", "Biodiversity conservation")): 0.0145,
    frozenset(("Soil and water conservation", "Windbreak and sand fixation")): 0.0140,
    frozenset(("Biodiversity conservation", "Windbreak and sand fixation")): 0.0140,
}

def pair_target_gap_rel(a: str, b: str) -> float:
    return float(PAIR_TARGET_GAP_REL.get(frozenset((a, b)), TARGET_GAP_REL))

# True-3D sidewall styling.  Slightly brighter walls avoid dark fissures between
# newly separated blocks while preserving a clear 3-D relief cue.
SIDE_DARKEN = float(os.environ.get("FIG8_SIDE_DARKEN", "0.84"))
SIDE_EDGE_DARKEN = float(os.environ.get("FIG8_SIDE_EDGE_DARKEN", "0.82"))

# =============================================================================
# 6. HELPERS
# =============================================================================
def load_indicator_source(root: Path) -> tuple[pd.DataFrame, Path]:
    path = root / "Fig8_indicator_187.csv"
    d = pd.read_csv(path)
    if len(d) != 187 or d[HYDRO_COL].nunique() != 187:
        raise RuntimeError("Indicator scope mismatch")
    d = d.rename(columns={"dominant_negative_indicator": INDICATOR_COL,
                          "recommended_map_group": INDICATOR_GROUP_COL})
    freq = d[INDICATOR_COL].value_counts()
    expected = d[INDICATOR_COL].map(lambda x: x if freq[x] >= 2 else "Other indicators")
    if not expected.equals(d[INDICATOR_GROUP_COL]):
        raise RuntimeError("Indicator grouping mismatch")
    INDICATOR_ORDER[:] = sorted(freq[freq>=2].index,key=lambda x:(-freq[x],x))+["Other indicators"]
    if not set(INDICATOR_ORDER) <= set(INDICATOR_COLORS):
        raise RuntimeError("Unmapped indicator colors")
    return d[[HYDRO_COL,INDICATOR_COL,INDICATOR_GROUP_COL]],path


def read_vector(path: Path) -> gpd.GeoDataFrame:
    try:
        return gpd.read_file(path, engine="pyogrio")
    except Exception:
        return gpd.read_file(path)


def darken(color: str, factor: float = 0.75) -> str:
    rgb = np.asarray(to_rgb(color), dtype=float)
    return to_hex(np.clip(rgb * factor, 0, 1))


def lighten(color: str, factor: float = 0.30) -> str:
    rgb = np.asarray(to_rgb(color), dtype=float)
    return to_hex(np.clip(rgb + (1 - rgb) * factor, 0, 1))


def context_legend_face(context: str) -> str:
    """Legend face for an ECR/non-ECR context."""
    if context == "Non-ECR":
        return "#DDE1E6"
    return lighten(ECR_CONTEXT_COLORS[context], 0.62)


def context_boundary_color(context: str) -> str:
    """Exact dissolve boundary colour shared by the map and the legend."""
    if context == "Non-ECR":
        return "#858C94"
    return darken(ECR_CONTEXT_COLORS[context], 0.65)



def geom_parts(geom):
    if geom is None or geom.is_empty:
        return []
    geom = make_valid(geom)
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty]
    if isinstance(geom, GeometryCollection):
        out = []
        for g in geom.geoms:
            out.extend(geom_parts(g))
        return out
    return []


def line_parts(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if not g.is_empty]
    if isinstance(geom, GeometryCollection):
        out = []
        for g in geom.geoms:
            out.extend(line_parts(g))
        return out
    return []


def ring_xyz(coords, z):
    return [(float(x), float(y), float(z)) for x, y in coords]


def add_top_face(ax, poly: Polygon, z: float, fc: str, ec: str, lw: float, zorder: float | None = 10):
    if poly is None or poly.is_empty:
        return
    coll = Poly3DCollection(
        [ring_xyz(list(poly.exterior.coords), z)],
        facecolors=fc, edgecolors=ec, linewidths=lw,
        alpha=1.0, zsort="max",
    )
    if zorder is not None:
        coll.set_zorder(zorder)
    ax.add_collection3d(coll)


def add_sidewall_ribs(ax, poly: Polygon, z: float):
    """Draw sparse white vertical ribs on an exterior sidewall only."""
    if not SIDE_RIB_ENABLED or z <= 0:
        return
    ring = LineString(poly.exterior.coords)
    if ring.is_empty or ring.length <= 0:
        return

    n = int(round(ring.length / max(SIDE_RIB_SPACING_M, 1.0)))
    n = max(SIDE_RIB_MIN_PER_PART, min(SIDE_RIB_MAX_PER_PART, n))
    # Exclude the duplicate endpoint so the seam does not get a double-thick rib.
    distances = np.linspace(0.0, ring.length, n, endpoint=False)
    z0 = min(max(SIDE_RIB_BOTTOM_GAP, 0.0), z * 0.08)
    z1 = max(z0, z - min(max(SIDE_RIB_TOP_GAP, 0.0), z * 0.06))

    for d in distances:
        p = ring.interpolate(float(d))
        ax.plot(
            [p.x, p.x], [p.y, p.y], [z0, z1],
            color=SIDE_RIB_COLOR, linewidth=SIDE_RIB_LW,
            alpha=SIDE_RIB_ALPHA, solid_capstyle="round",
        )


def add_solid_plateau(ax, geom, z: float, context: str):
    """Draw one dissolved solid plateau with sidewall-only white relief ribs."""
    side_fc = darken(ECR_CONTEXT_COLORS[context], SIDE_DARKEN)
    side_ec = darken(ECR_CONTEXT_COLORS[context], SIDE_EDGE_DARKEN)
    top_fc = lighten(ECR_CONTEXT_COLORS[context], 0.68)
    boundary_color = context_boundary_color(context)

    for poly in geom_parts(geom):
        # Pale structural top — later completely draped by the scientific top pass.
        ax.add_collection3d(Poly3DCollection(
            [ring_xyz(list(poly.exterior.coords), z)],
            facecolors=top_fc,
            edgecolors=boundary_color,
            linewidths=PLATEAU_TOP_EDGE_LW,
            alpha=STRUCTURE_TOP_ALPHA,
            zsort="max",
        ))

        # TRUE-3D exterior wall only. Interior holes never create physical walls.
        coords = list(poly.exterior.coords)
        quads = []
        for i in range(len(coords) - 1):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            quads.append([
                (x1, y1, 0.0), (x2, y2, 0.0),
                (x2, y2, z), (x1, y1, z),
            ])
        if quads:
            ax.add_collection3d(Poly3DCollection(
                quads,
                facecolors=side_fc,
                edgecolors=side_ec,
                linewidths=PLATEAU_SIDE_EDGE_LW,
                alpha=SIDE_ALPHA,
                zsort="average",
            ))

        # White vertical ribs are drawn AFTER the wall polygons and BEFORE the
        # scientific top pass. They therefore remain confined to visible walls.
        add_sidewall_ribs(ax, poly, z)


def add_solid_plateau_wall_fragments(ax, geom, z: float, context: str):
    """Draw each exterior wall quad as an independently depth-sorted fragment.

    Top faces are deliberately omitted.  This creates a raster foreground mask
    made only of physical sidewall fragments, rather than rejecting an entire
    dissolved plateau or top-face collection.
    """
    # This pass is only the depth-tested physical occluder. Keep it visually
    # subordinate to the independently rendered scientific top-face pass.
    side_fc = lighten(darken(ECR_CONTEXT_COLORS[context], SIDE_DARKEN), 0.18)
    side_ec = darken(side_fc, 0.88)
    for poly in geom_parts(geom):
        coords = list(poly.exterior.coords)
        for i in range(len(coords) - 1):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]
            quad = [[
                (x1, y1, 0.0), (x2, y2, 0.0),
                (x2, y2, z), (x1, y1, z),
            ]]
            ax.add_collection3d(Poly3DCollection(
                quad,
                facecolors=side_fc,
                edgecolors=side_ec,
                linewidths=OCCLUSION_WALL_EDGE_LW,
                alpha=OCCLUSION_WALL_ALPHA,
                zsort="average",
            ))
        # Ribs are intentionally omitted from this composited occlusion pass.


def add_shadow(ax, geom, z, context):
    scale = 0.55 + 0.45 * z / max(CONTEXT_Z.values())
    dx, dy = SHADOW_SHIFT_X * scale, SHADOW_SHIFT_Y * scale
    color = darken(ECR_CONTEXT_COLORS[context], 0.48)
    for poly in geom_parts(geom):
        ext = [(x + dx, y + dy, 0.0) for x, y in poly.exterior.coords]
        ax.add_collection3d(Poly3DCollection(
            [ext], facecolors=color, edgecolors="none",
            alpha=SHADOW_ALPHA, zsort="min",
        ))




def exterior_boundary_only(geom):
    """Return only Polygon/MultiPolygon exterior rings; never interior holes."""
    lines = []
    for poly in geom_parts(geom):
        if isinstance(poly, Polygon):
            lines.append(LineString(poly.exterior.coords))
    if not lines:
        return GeometryCollection()
    if len(lines) == 1:
        return lines[0]
    return MultiLineString(lines)


def add_plateau_outline(ax, geom, z: float, context: str, lw: float = PLATEAU_TOP_EDGE_LW, zorder: float | None = 30):
    # EXACT same colour as the legend swatch edge.
    color = context_boundary_color(context)
    add_line3d(ax, exterior_boundary_only(geom), z, color, linewidth=lw, alpha=1.0, zorder=zorder)


def add_non_ecr_overlay_outline(ax, geom, z: float, lw: float = NON_ECR_OUTLINE_LW, zorder: float | None = 30):
    add_line3d(ax, geom.boundary, z, context_boundary_color("Non-ECR"), linewidth=lw, alpha=NON_ECR_OUTLINE_ALPHA, zorder=zorder)


def build_basin_outer_boundary(plateau_geoms):
    """Build the total watershed outer boundary from the four physical plateaus."""
    merged = None
    for ctx in ECR_ORDER:
        geom = plateau_geoms[ctx]
        merged = geom if merged is None else make_valid(merged.union(geom))
    return make_valid(merged).boundary


def add_basin_outer_outline(ax, plateau_geoms):
    """
    Draw the strongest neutral watershed silhouette.

    The basin outline is split by plateau context so each segment is placed at
    that context's own EEQI-scaled top Z. This preserves the four real visual
    heights while still giving the entire watershed one highest-level outline.
    """
    basin_outer = build_basin_outer_boundary(plateau_geoms)
    for ctx in ECR_ORDER:
        pg = plateau_geoms[ctx]
        try:
            seg = pg.boundary.intersection(basin_outer)
        except Exception:
            seg = None
        if seg is None or seg.is_empty:
            continue
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE + TOP_EPS + BASIN_OUTLINE_Z_EPS
        add_line3d(
            ax, seg, z, BASIN_OUTLINE_COLOR,
            linewidth=BASIN_OUTLINE_LW, alpha=BASIN_OUTLINE_ALPHA
        )


def add_line3d(ax, geom, z, color, linewidth=1.0, alpha=1.0, zorder: float | None = 30):
    if geom is None or geom.is_empty:
        return
    for line in line_parts(geom):
        xs, ys = line.xy
        kwargs = dict(color=color, linewidth=linewidth, alpha=alpha, solid_capstyle="round")
        if zorder is not None:
            kwargs["zorder"] = zorder
        ax.plot(xs, ys, np.full(len(xs), z), **kwargs)


def style_3d_axis(ax, bounds, zmax):
    xmin, ymin, xmax, ymax = bounds
    w, h = xmax - xmin, ymax - ymin
    ax.set_xlim(xmin - 0.045 * w, xmax + 0.045 * w)
    ax.set_ylim(ymin - 0.055 * h, ymax + 0.055 * h)
    ax.set_zlim(0, zmax + 3)
    ax.set_proj_type(PROJ_TYPE)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax.set_box_aspect(BOX_ASPECT)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.line.set_color((1, 1, 1, 0))
    ax.patch.set_alpha(0)


def normalize_river_name(value):
    """Normalize an individual river-identity value to one of four canonical names.

    Generic basin descriptors such as `辽河干流流域` are rejected so the `所在流`
    field cannot accidentally classify every reach as Liao River.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    sl = s.lower().replace("_", " ").replace("-", " ")

    if ("流域" in s or "basin" in sl or "watershed" in sl) and not any(
        key in s for key in ["大辽河", "太子河", "浑河"]
    ):
        return None
    if "大辽河" in s or "大辽" in s or "daliao" in sl or "da liao" in sl:
        return "Daliao River"
    if "太子河" in s or "太子" in s or "taizi" in sl or "tai zi" in sl:
        return "Taizi River"
    if "浑河" in s or sl == "hun river" or sl.startswith("hun "):
        return "Hun River"
    if s == "辽河" or sl == "liao river" or sl.startswith("liao river "):
        return "Liao River"
    return None


def detect_river_identity(rivers):
    """Audit text fields and select the one that stores individual river names."""
    candidate_cols = []
    preferred = [
        "河流名", "河流名称", "河名", "名称", "NAME", "Name", "name",
        "river_name", "RIVER_NAME", "river", "River", "RIVER", "RIVER1",
    ]
    for c in preferred:
        if c in rivers.columns and c not in candidate_cols:
            candidate_cols.append(c)
    for c in rivers.columns:
        if c == rivers.geometry.name or c in candidate_cols:
            continue
        if rivers[c].dtype == object or str(rivers[c].dtype).startswith("string"):
            candidate_cols.append(c)

    audits = []
    best_col = None
    best_map = None
    best_score = (-1, -1)
    for c in candidate_cols:
        mapped = rivers[c].map(normalize_river_name)
        classes = sorted(set(mapped.dropna().tolist()))
        n_rows = int(mapped.notna().sum())
        score = (len(classes), n_rows)
        audits.append({
            "field": c,
            "n_mapped_rows": n_rows,
            "n_canonical_classes": len(classes),
            "canonical_classes": "; ".join(classes),
        })
        if score > best_score:
            best_score = score
            best_col = c
            best_map = mapped

    audit_df = (
        pd.DataFrame(audits).sort_values(
            ["n_canonical_classes", "n_mapped_rows"], ascending=False
        )
        if audits else
        pd.DataFrame(columns=["field", "n_mapped_rows", "n_canonical_classes", "canonical_classes"])
    )

    print("\n=== RIVER SOURCE AUDIT ===")
    print("RIVER_SOURCE =", RIVER_GPKG)
    print("columns =", list(rivers.columns))
    if len(audit_df):
        print(audit_df.head(20).to_string(index=False))

    if best_col is None or best_map is None or best_score[0] < 2:
        raise RuntimeError(
            "Could not identify an individual-river name field in 辽浑太河流.shp. "
            "The script deliberately refuses to use a generic basin field such as 所在流. "
            "Inspect the printed RIVER SOURCE AUDIT and add the true name field to preferred list."
        )

    out = rivers.copy()
    out["_river_canonical"] = best_map
    print("SELECTED_RIVER_IDENTITY_FIELD =", best_col)
    print(
        out[[best_col, "_river_canonical"]]
        .drop_duplicates()
        .sort_values(["_river_canonical", best_col], na_position="last")
        .head(100)
        .to_string(index=False)
    )
    return out, best_col, audit_df


def build_formal_table_from_display(gdf):
    return gdf.sort_values(HYDRO_COL).drop_duplicates(subset=[HYDRO_COL], keep="first").copy()


def compute_context_z_from_formal(gdf_formal):
    summary = pd.read_csv(INPUT_DIR / "Fig8_context_summary.csv").set_index("ECR_context")
    stats = gdf_formal.groupby(FORMAL_CONTEXT_COL)[EEQI_FIELD].agg(n="size",mean_EEQI="mean")
    if stats.n.to_dict() != LOCKED_FORMAL_COUNTS:
        raise RuntimeError("Formal counts changed")
    np.testing.assert_allclose(stats.mean_EEQI,summary.loc[stats.index,"mean_EEQI"],rtol=0,atol=1e-12)
    order = stats.loc[ECR_ORDER,"mean_EEQI"].sort_values(ascending=False).index.tolist()
    context_z = dict(zip(order,[16.0,10.4,7.2,4.0]))
    qa = pd.DataFrame({"context":ECR_ORDER, "formal_n":[stats.loc[c,"n"] for c in ECR_ORDER],
        "mean_EEQI":[stats.loc[c,"mean_EEQI"] for c in ECR_ORDER],
        "mean_EEQI_rank_desc":[order.index(c)+1 for c in ECR_ORDER],
        "plateau_height_cartographic":[context_z[c] for c in ECR_ORDER],
        "plateau_height_render":[context_z[c]*Z_VISUAL_SCALE for c in ECR_ORDER],
        "height_mapping":"rank-preserving_not_proportional"})
    np.testing.assert_allclose(qa.plateau_height_cartographic,summary.loc[ECR_ORDER,"rank_height"],rtol=0,atol=1e-12)
    return context_z, qa


def assign_non_ecr_height_hosts(gdf):
    out = gdf.copy()
    out["_height_context"] = out[DISPLAY_CONTEXT_COL]
    out["_height_host_method"] = "self_ECR_context"

    ecr_geoms = {ctx: make_valid(out.loc[out[DISPLAY_CONTEXT_COL] == ctx, "geometry"].unary_union) for ctx in ECR_ORDER}
    qa = []
    for idx in out.index[out[DISPLAY_CONTEXT_COL] == "Non-ECR"]:
        row = out.loc[idx]
        geom = row.geometry
        hyd = int(row[HYDRO_COL])
        shared = {}
        for ctx, cg in ecr_geoms.items():
            try:
                shared[ctx] = float(geom.boundary.intersection(cg.boundary).length)
            except Exception:
                shared[ctx] = 0.0

        if hyd in NON_ECR_HOST_OVERRIDE:
            host = NON_ECR_HOST_OVERRIDE[hyd]
            method = "manual_cartographic_override"
        else:
            positive = {k: v for k, v in shared.items() if v > 0.01}
            if positive:
                host = max(positive, key=positive.get)
                method = "longest_shared_boundary"
            else:
                dist = {ctx: float(geom.distance(cg)) for ctx, cg in ecr_geoms.items()}
                host = min(dist, key=dist.get)
                method = "nearest_ECR_fallback"
        out.at[idx, "_height_context"] = host
        out.at[idx, "_height_host_method"] = method
        qa.append({"HydroID": hyd, "display_unit": str(row[DISPLAY_UNIT_COL]), "height_host": host, "method": method})
    return out, pd.DataFrame(qa)


def context_direction_vectors(plateau_geoms):
    """
    V49.1 fixed oblique cartographic separation directions.

    The original centroid-radial vectors are retained only as a QA fallback if
    a context is absent from EXPLODE_DIRECTION_DEG.  This makes the exploded
    view visually stable between runs and prevents nearly collinear separation.
    """
    merged = None
    for ctx in ECR_ORDER:
        geom = plateau_geoms[ctx]
        merged = geom if merged is None else make_valid(merged.union(geom))
    c0 = merged.centroid

    out = {}
    for ctx in ECR_ORDER:
        if ctx in EXPLODE_DIRECTION_DEG:
            th = math.radians(float(EXPLODE_DIRECTION_DEG[ctx]))
            out[ctx] = (math.cos(th), math.sin(th))
            continue

        c = plateau_geoms[ctx].centroid
        dx, dy = float(c.x - c0.x), float(c.y - c0.y)
        d = math.hypot(dx, dy)
        out[ctx] = (1.0, 0.0) if d <= 1e-12 else (dx / d, dy / d)
    return out


def pairwise_explode_metrics(geoms):
    records = []
    overlaps = 0
    min_gap = np.inf
    max_gap = 0.0
    for i, a in enumerate(ECR_ORDER):
        for b in ECR_ORDER[i + 1:]:
            ga, gb = geoms[a], geoms[b]
            try:
                ia = float(ga.intersection(gb).area)
            except Exception:
                ia = np.nan
            try:
                gap = float(ga.distance(gb))
            except Exception:
                gap = np.nan
            if np.isfinite(ia) and ia > 1.0:
                overlaps += 1
            if np.isfinite(gap):
                min_gap = min(min_gap, gap)
                max_gap = max(max_gap, gap)
            records.append({
                "context_A": a,
                "context_B": b,
                "pair_key": "||".join(sorted([a, b])),
                "overlap_area_m2": ia,
                "gap_m": gap,
            })
    return overlaps, min_gap, max_gap, pd.DataFrame(records)


def identify_original_contact_pairs(plateau_geoms, diag):
    """
    Identify only those module pairs that actually form the original joined
    mosaic (touch/intersect or lie within a very small contact tolerance).

    Adaptive clearance is then required only for these originally connected
    pairs.  Naturally distant pairs do not force unnecessary global scattering.
    """
    contact_tol = ORIGINAL_CONTACT_REL * diag
    _, _, _, pairdf = pairwise_explode_metrics(plateau_geoms)
    pairdf = pairdf.copy()
    pairdf["original_contact_tolerance_m"] = contact_tol
    pairdf["is_original_contact_pair"] = (
        (pairdf["overlap_area_m2"].fillna(0) > 1.0)
        | (pairdf["gap_m"].fillna(np.inf) <= contact_tol)
    )
    keys = set(pairdf.loc[pairdf["is_original_contact_pair"], "pair_key"].tolist())
    if not keys:
        # Defensive fallback: use the closest pair(s) if topology unexpectedly
        # contains no touching pair after geometry repair/simplification.
        finite = pairdf[np.isfinite(pairdf["gap_m"])].copy()
        if len(finite):
            gmin = float(finite["gap_m"].min())
            keys = set(finite.loc[np.isclose(finite["gap_m"], gmin), "pair_key"].tolist())
            pairdf.loc[pairdf["pair_key"].isin(keys), "is_original_contact_pair"] = True
    return keys, pairdf


def controlled_explode_offsets(plateau_geoms, bounds):
    """
    V49.5 pair-specific adaptive-clearance search.

    Requirements:
      1) no physical plateau overlap;
      2) every originally contacting pair reaches its own target clearance;
      3) Water-source vs Soil-and-water receives a larger target gap;
      4) choose the smallest base displacement satisfying all requirements.

    This is cartographic only and never modifies formal assignments/statistics.
    """
    xmin, ymin, xmax, ymax = bounds
    diag = math.hypot(float(xmax - xmin), float(ymax - ymin))
    directions = context_direction_vectors(plateau_geoms)
    contact_keys, original_pair_qa = identify_original_contact_pairs(plateau_geoms, diag)

    # Attach pair-specific target to QA table.
    original_pair_qa = original_pair_qa.copy()
    original_pair_qa["pair_target_gap_rel"] = original_pair_qa.apply(
        lambda r: pair_target_gap_rel(str(r["context_A"]), str(r["context_B"])), axis=1
    )
    original_pair_qa["pair_target_gap_m"] = original_pair_qa["pair_target_gap_rel"] * diag

    if not EXPLODE_ENABLED:
        offsets = {ctx: (0.0, 0.0) for ctx in ECR_ORDER}
        n_overlap, min_gap, max_gap, pairdf = pairwise_explode_metrics(plateau_geoms)
        pairdf = pairdf.merge(
            original_pair_qa[["pair_key", "is_original_contact_pair", "pair_target_gap_rel", "pair_target_gap_m"]],
            on="pair_key", how="left"
        )
        summary = {
            "selected_rel": 0.0,
            "n_original_contact_pairs": int(len(contact_keys)),
            "n_overlapping_pairs": int(n_overlap),
            "min_target_pair_gap_m": float(min_gap) if np.isfinite(min_gap) else np.nan,
            "max_pairwise_gap_m": float(max_gap) if np.isfinite(max_gap) else np.nan,
            "max_translation_m": 0.0,
            "water_soil_target_gap_rel": pair_target_gap_rel("Water-source conservation", "Soil and water conservation"),
        }
        return offsets, plateau_geoms.copy(), pairdf, summary

    best = None
    best_score = np.inf
    rel = 0.0

    while rel <= EXPLODE_MAX_REL + 1e-12:
        offsets, shifted = {}, {}
        max_translation = 0.0

        for ctx in ECR_ORDER:
            ux, uy = directions[ctx]
            mult = float(EXPLODE_MULTIPLIER.get(ctx, 1.0))
            mag = rel * diag * mult
            dx, dy = ux * mag, uy * mag
            offsets[ctx] = (dx, dy)
            shifted[ctx] = translate(plateau_geoms[ctx], xoff=dx, yoff=dy)
            max_translation = max(max_translation, math.hypot(dx, dy))

        n_overlap, min_gap_all, max_gap_all, pairdf = pairwise_explode_metrics(shifted)
        pairdf = pairdf.merge(
            original_pair_qa[["pair_key", "is_original_contact_pair", "pair_target_gap_rel", "pair_target_gap_m"]],
            on="pair_key", how="left"
        )
        target_df = pairdf[pairdf["pair_key"].isin(contact_keys)].copy()

        if len(target_df):
            target_df["gap_m_num"] = pd.to_numeric(target_df["gap_m"], errors="coerce")
            target_df["target_m_num"] = pd.to_numeric(target_df["pair_target_gap_m"], errors="coerce")
            target_df["gap_deficit_m"] = np.maximum(
                0.0,
                target_df["target_m_num"] - target_df["gap_m_num"].fillna(0.0),
            )
            min_target_gap = float(target_df["gap_m_num"].min()) if target_df["gap_m_num"].notna().any() else np.nan
            gap_deficit = float(target_df["gap_deficit_m"].sum())
            all_target_clear = bool(
                (target_df["gap_m_num"].fillna(-np.inf) >= target_df["target_m_num"]).all()
            )
        else:
            target_default = TARGET_GAP_REL * diag
            min_target_gap = min_gap_all
            gap_deficit = max(0.0, target_default - (min_gap_all if np.isfinite(min_gap_all) else 0.0))
            all_target_clear = bool(np.isfinite(min_gap_all) and min_gap_all >= target_default)

        score = n_overlap * 1e15 + gap_deficit * 1e6 + max_translation
        if score < best_score:
            best_score = score
            best = (
                offsets, shifted, n_overlap, min_gap_all, max_gap_all,
                min_target_gap, pairdf.copy(), rel, max_translation
            )

        if n_overlap == 0 and all_target_clear:
            best = (
                offsets, shifted, n_overlap, min_gap_all, max_gap_all,
                min_target_gap, pairdf.copy(), rel, max_translation
            )
            break

        rel += EXPLODE_STEP_REL

    if best is None:
        raise RuntimeError("V49.5 pair-specific adaptive-clearance search failed.")

    offsets, shifted, n_overlap, min_gap_all, max_gap_all, min_target_gap, pairdf, rel, max_translation = best
    summary = {
        "selected_rel": float(rel),
        "n_original_contact_pairs": int(len(contact_keys)),
        "n_overlapping_pairs": int(n_overlap),
        "min_target_pair_gap_m": float(min_target_gap) if np.isfinite(min_target_gap) else np.nan,
        "min_pairwise_gap_m": float(min_gap_all) if np.isfinite(min_gap_all) else np.nan,
        "max_pairwise_gap_m": float(max_gap_all) if np.isfinite(max_gap_all) else np.nan,
        "max_translation_m": float(max_translation),
        "water_soil_target_gap_rel": pair_target_gap_rel("Water-source conservation", "Soil and water conservation"),
    }
    return offsets, shifted, pairdf, summary

def apply_explode_offsets(gdf, offsets):
    """Move display units with their ECR height host; values are untouched."""
    out = gdf.copy()
    moved_geoms, xoffs, yoffs = [], [], []
    for _, row in out.iterrows():
        ctx = row["_height_context"]
        dx, dy = offsets.get(ctx, (0.0, 0.0))
        moved_geoms.append(translate(row.geometry, xoff=dx, yoff=dy))
        xoffs.append(dx); yoffs.append(dy)
    out["_explode_xoff"] = xoffs
    out["_explode_yoff"] = yoffs
    out["geometry"] = moved_geoms
    return out


def move_geometry_by_context(geom, context, offsets):
    dx, dy = offsets.get(context, (0.0, 0.0))
    return translate(geom, xoff=dx, yoff=dy)


def build_height_plateaus(gdf):
    """Exactly four physical plateaus, Non-ECR merged into its host plateau."""
    geoms = {}
    for ctx in ECR_ORDER:
        sub = gdf[gdf["_height_context"] == ctx]
        if len(sub) == 0:
            raise RuntimeError(f"No geometry in height plateau: {ctx}")
        geoms[ctx] = make_valid(sub.geometry.unary_union)
    return geoms


def build_structure_outline_groups(gdf):
    """Actual display identities for top outlines; Non-ECR remains grey."""
    groups = []
    for (sctx, hctx), sub in gdf.groupby([DISPLAY_CONTEXT_COL, "_height_context"], sort=False):
        groups.append((str(sctx), str(hctx), make_valid(sub.geometry.unary_union)))
    return groups


def scientific_top_color(row, panel, norm):
    if panel == "a":
        return CONSTRAINT_COLORS.get(row[CONSTRAINT_COL], "#DDDDDD")
    if panel == "c":
        return INDICATOR_COLORS.get(row.get(INDICATOR_GROUP_COL, "Other indicators"), "#948F8D")
    val = pd.to_numeric(row[ABS_SHAP_COL], errors="coerce")
    if pd.isna(val):
        val = CB_VMIN
    return to_hex(CB_CMAP(norm(float(val))))


def add_rivers_to_top(ax, rivers, original_plateau_geoms, offsets, panel_name="?", depth_aware=False):
    """Draw four named rivers on scientific top faces and fail if any is absent."""
    if rivers is None or len(rivers) == 0:
        raise RuntimeError("River source is empty; final Fig. 8 export is blocked.")
    if "_river_canonical" not in rivers.columns:
        raise RuntimeError("River source has not passed detect_river_identity().")

    draw_counts = {k: 0 for k in RIVER_ORDER}
    for _, rr in rivers.iterrows():
        canonical = rr.get("_river_canonical", None)
        if canonical not in RIVER_ORDER:
            continue
        color = RIVER_COLORS[canonical]
        lw = RIVER_LW[canonical]

        for ctx, pg_orig in original_plateau_geoms.items():
            try:
                clip = rr.geometry.intersection(pg_orig)
            except Exception:
                continue
            if clip is None or clip.is_empty:
                continue

            clip = move_geometry_by_context(clip, ctx, offsets)
            z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE + TOP_EPS + RIVER_Z_EPS
            river_zorder = None if depth_aware else 1000
            river_top_zorder = None if depth_aware else 1010
            add_line3d(ax, clip, z, RIVER_HALO_COLOR, linewidth=RIVER_HALO_LW, alpha=0.98, zorder=river_zorder)
            add_line3d(ax, clip, z + 0.05, color, linewidth=lw, alpha=1.0, zorder=river_top_zorder)
            draw_counts[canonical] += max(1, len(line_parts(clip)))

    print(f"RIVER_DRAW_COUNTS panel-{panel_name} =", draw_counts)
    missing = [k for k, v in draw_counts.items() if v == 0]
    if missing:
        raise RuntimeError(
            f"Major rivers not rendered in panel-{panel_name}: {missing}. "
            "Check RIVER SOURCE AUDIT before exporting final Fig. 8."
        )
    return draw_counts


def build_original_basin_outer_boundary(original_plateau_geoms):
    merged = None
    for ctx in ECR_ORDER:
        geom = original_plateau_geoms[ctx]
        merged = geom if merged is None else make_valid(merged.union(geom))
    return make_valid(merged).boundary


def add_original_basin_outer_outline(ax, original_plateau_geoms, original_basin_outer, offsets, zorder: float | None = 30):
    """
    Draw only those plateau edges that belonged to the original watershed exterior.
    Newly exposed exploded-view internal edges stay context-coloured, so the four
    dissolved blocks remain distinguishable after separation.
    """
    for ctx in ECR_ORDER:
        try:
            seg = original_plateau_geoms[ctx].boundary.intersection(original_basin_outer)
        except Exception:
            seg = None
        if seg is None or seg.is_empty:
            continue
        seg = move_geometry_by_context(seg, ctx, offsets)
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE + TOP_EPS + BASIN_OUTLINE_Z_EPS
        add_line3d(ax, seg, z, BASIN_OUTLINE_COLOR, linewidth=BASIN_OUTLINE_LW, alpha=BASIN_OUTLINE_ALPHA, zorder=zorder)


def rgba_from_figure(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    arr = np.asarray(canvas.buffer_rgba()).copy()
    return arr


def render_structure_pass(gdf, plateau_geoms, panel_size=(7.2, 5.15)):
    fig = plt.figure(figsize=panel_size, dpi=COMPOSITOR_DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.patch.set_alpha(0)

    # shadows first
    for ctx in sorted(ECR_ORDER, key=lambda c: CONTEXT_Z[c]):
        add_shadow(ax, plateau_geoms[ctx], CONTEXT_Z[ctx], ctx)

    # low plateau first, high plateau last; only four dissolved solids
    for ctx in sorted(ECR_ORDER, key=lambda c: CONTEXT_Z[c]):
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE
        add_solid_plateau(ax, plateau_geoms[ctx], z, ctx)

    zmax = max(CONTEXT_Z.values()) * Z_VISUAL_SCALE
    style_3d_axis(ax, gdf.total_bounds, zmax)
    rgba = rgba_from_figure(fig)
    plt.close(fig)
    return rgba


def render_scientific_top_pass(gdf, rivers, plateau_geoms, original_plateau_geoms, original_basin_outer, offsets, panel, panel_size=(7.2, 5.15)):
    fig = plt.figure(figsize=panel_size, dpi=COMPOSITOR_DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", computed_zorder=False)
    ax.patch.set_alpha(0)
    norm = Normalize(vmin=CB_VMIN, vmax=CB_VMAX)

    rows = gdf.sort_values(["_z_render", DISPLAY_CONTEXT_COL]).copy()
    for _, row in rows.iterrows():
        z = float(row["_z_render"]) + TOP_EPS
        fc = scientific_top_color(row, panel, norm)
        for poly in geom_parts(row.geometry):
            add_top_face(ax, poly, z, fc, TOP_INTERNAL_EDGE, TOP_INTERNAL_LW, zorder=10)

    # V49.5.1 hierarchy fix:
    # 1) draw a subtle neutral basin silhouette UNDER the module boundaries;
    # 2) draw the four ECR dissolve outlines above it using darker same-series colours;
    # 3) draw Non-ECR identity outline;
    # 4) draw rivers at the highest cartographic level.
    # This prevents the old #303438 basin line from visually turning all ECR
    # boundaries black on the map while the legend alone showed coloured edges.
    add_original_basin_outer_outline(ax, original_plateau_geoms, original_basin_outer, offsets)

    for ctx in ECR_ORDER:
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE + TOP_EPS + 0.14
        add_plateau_outline(ax, plateau_geoms[ctx], z, ctx)

    for sctx, hctx, geom in build_structure_outline_groups(gdf):
        if sctx != "Non-ECR":
            continue
        z = CONTEXT_Z[hctx] * Z_VISUAL_SCALE + TOP_EPS + 0.18
        add_non_ecr_overlay_outline(ax, geom, z)

    add_rivers_to_top(ax, rivers, original_plateau_geoms, offsets, panel_name=panel)
    zmax = max(CONTEXT_Z.values()) * Z_VISUAL_SCALE
    style_3d_axis(ax, gdf.total_bounds, zmax)
    rgba = rgba_from_figure(fig)
    plt.close(fig)
    return rgba


def alpha_composite_rgba(bottom, top):
    b = Image.fromarray(bottom, mode="RGBA")
    t = Image.fromarray(top, mode="RGBA")
    return np.asarray(Image.alpha_composite(b, t))


def crop_panel_rgba(img, pad=22, white_thr=250, alpha_thr=3):
    """
    Crop only transparent / nearly-white outer margins from a rendered panel.

    The scientific map, True-3D sidewalls, rivers and top-face data are not
    rescaled independently; the entire rendered panel is cropped as one image.
    This increases map occupancy while preserving identical geometry and camera
    among panels a-c.
    """
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return arr

    rgb_mask = np.any(arr[..., :3] < white_thr, axis=2)
    if arr.shape[2] >= 4:
        alpha_mask = arr[..., 3] > alpha_thr
        mask = rgb_mask & alpha_mask
    else:
        mask = rgb_mask

    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return arr

    x0 = max(0, int(xs.min()) - int(pad))
    x1 = min(arr.shape[1], int(xs.max()) + int(pad) + 1)
    y0 = max(0, int(ys.min()) - int(pad))
    y1 = min(arr.shape[0], int(ys.max()) + int(pad) + 1)
    return arr[y0:y1, x0:x1]


def show_spatial_panel(ax, img, title, panel_label, crop_pad=22):
    """Display one publication spatial panel with consistent auto-cropping."""
    ax.imshow(crop_panel_rgba(img, pad=crop_pad), interpolation="none")
    ax.axis("off")
    ax.set_title(
        f"({panel_label})  {title}",
        loc="left", x=0.012, pad=5,
        fontsize=PANEL_TITLE_FONTSIZE,
        fontweight="bold",
    )


def render_true_occluded_panel(gdf, rivers, plateau_geoms, original_plateau_geoms, original_basin_outer, offsets, panel, panel_size=(7.2, 5.15)):
    """Render solids and scientific topography in one depth-sorted 3-D scene.

    This intentionally replaces the former RGBA alpha compositor.  All top
    faces, outlines and river strokes enter the same Axes3D draw pass as the
    physical platform walls, so hidden rear geometry is not re-imposed over a
    foreground plateau after rasterisation.
    """
    fig = plt.figure(figsize=panel_size, dpi=COMPOSITOR_DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.patch.set_alpha(0)
    norm = Normalize(vmin=CB_VMIN, vmax=CB_VMAX)

    for ctx in sorted(ECR_ORDER, key=lambda c: CONTEXT_Z[c]):
        add_shadow(ax, plateau_geoms[ctx], CONTEXT_Z[ctx], ctx)
        add_solid_plateau(ax, plateau_geoms[ctx], CONTEXT_Z[ctx] * Z_VISUAL_SCALE, ctx)

    rows = gdf.sort_values(["_z_render", DISPLAY_CONTEXT_COL]).copy()
    for _, row in rows.iterrows():
        z = float(row["_z_render"]) + TOP_EPS
        fc = scientific_top_color(row, panel, norm)
        for poly in geom_parts(row.geometry):
            add_top_face(ax, poly, z, fc, TOP_INTERNAL_EDGE, TOP_INTERNAL_LW, zorder=None)

    # In unified rendering, every cartographic line participates in the same
    # depth ordering as the physical walls; no high zorder can force it visible.
    add_original_basin_outer_outline(ax, original_plateau_geoms, original_basin_outer, offsets, zorder=None)
    for ctx in ECR_ORDER:
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE + TOP_EPS + 0.14
        add_plateau_outline(ax, plateau_geoms[ctx], z, ctx, zorder=None)
    for sctx, hctx, geom in build_structure_outline_groups(gdf):
        if sctx == "Non-ECR":
            z = CONTEXT_Z[hctx] * Z_VISUAL_SCALE + TOP_EPS + 0.18
            add_non_ecr_overlay_outline(ax, geom, z, zorder=None)
    add_rivers_to_top(ax, rivers, original_plateau_geoms, offsets, panel_name=panel, depth_aware=True)

    zmax = max(CONTEXT_Z.values()) * Z_VISUAL_SCALE
    style_3d_axis(ax, gdf.total_bounds, zmax)
    rgba = rgba_from_figure(fig)
    plt.close(fig)
    return rgba


OCCLUSION_DEBUG_LAYERS = {}


def _project_depth_vertices(ax, xyz, canvas_height):
    """Project 3-D vertices to image pixels and Matplotlib camera depth."""
    pts = np.asarray(xyz, dtype=float)
    tx, ty, tz = proj3d.proj_transform(pts[:, 0], pts[:, 1], pts[:, 2], ax.get_proj())
    pixels = ax.transData.transform(np.column_stack([tx, ty]))
    pixels[:, 1] = canvas_height - pixels[:, 1]
    return pixels, np.asarray(tz, dtype=float)


def _rasterize_depth_triangle(depth_buffer, pixels, depths):
    """Write one projected triangle into a nearest-fragment depth buffer."""
    h, w = depth_buffer.shape
    x0 = max(0, int(math.floor(np.min(pixels[:, 0]))))
    x1 = min(w - 1, int(math.ceil(np.max(pixels[:, 0]))))
    y0 = max(0, int(math.floor(np.min(pixels[:, 1]))))
    y1 = min(h - 1, int(math.ceil(np.max(pixels[:, 1]))))
    if x1 < x0 or y1 < y0:
        return

    p0, p1, p2 = pixels
    denom = ((p1[1] - p2[1]) * (p0[0] - p2[0]) +
             (p2[0] - p1[0]) * (p0[1] - p2[1]))
    if abs(denom) < 1e-12:
        return
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    w0 = ((p1[1] - p2[1]) * (xx - p2[0]) +
          (p2[0] - p1[0]) * (yy - p2[1])) / denom
    w1 = ((p2[1] - p0[1]) * (xx - p2[0]) +
          (p0[0] - p2[0]) * (yy - p2[1])) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-8) & (w1 >= -1e-8) & (w2 >= -1e-8)
    if not np.any(inside):
        return
    fragment_depth = w0 * depths[0] + w1 * depths[1] + w2 * depths[2]
    view = depth_buffer[y0:y1 + 1, x0:x1 + 1]
    view[inside] = np.minimum(view[inside], fragment_depth[inside])


def _depth_projection_axis(gdf):
    """Create the same camera/viewport used by the scientific raster pass."""
    fig = plt.figure(figsize=(7.2, 5.15), dpi=COMPOSITOR_DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.patch.set_alpha(0)
    zmax = max(CONTEXT_Z.values()) * Z_VISUAL_SCALE
    style_3d_axis(ax, gdf.total_bounds, zmax)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    width, height = canvas.get_width_height()
    return fig, ax, width, height


def _top_face_depth_buffer(gdf, ax, width, height):
    depth = np.full((height, width), np.inf, dtype=np.float32)
    for _, row in gdf.iterrows():
        z = float(row["_z_render"]) + TOP_EPS
        for poly in geom_parts(row.geometry):
            for tri in triangulate(poly):
                # Reject Delaunay triangles crossing concavities or holes.
                if not poly.covers(tri):
                    continue
                coords = list(tri.exterior.coords)[:3]
                pixels, depths = _project_depth_vertices(
                    ax, [(x, y, z) for x, y in coords], height
                )
                _rasterize_depth_triangle(depth, pixels, depths)
    return depth


def _wall_depth_buffer(gdf, plateau_geoms, ax, width, height):
    depth = np.full((height, width), np.inf, dtype=np.float32)
    for ctx in ECR_ORDER:
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE
        for poly in geom_parts(plateau_geoms[ctx]):
            coords = list(poly.exterior.coords)
            for i in range(len(coords) - 1):
                x1, y1 = coords[i]
                x2, y2 = coords[i + 1]
                quad = [(x1, y1, 0.0), (x2, y2, 0.0),
                        (x2, y2, z), (x1, y1, z)]
                for indices in ((0, 1, 2), (0, 2, 3)):
                    tri = [quad[k] for k in indices]
                    pixels, depths = _project_depth_vertices(ax, tri, height)
                    _rasterize_depth_triangle(depth, pixels, depths)
    return depth


def fragment_depth_visible_wall_mask(gdf, plateau_geoms):
    """Return a z-buffer visibility decision for every sidewall pixel.

    Matplotlib camera depth is smaller nearer the camera.  A wall fragment is
    retained only in empty space or when it is strictly nearer than the top
    face occupying the same projected pixel.  This avoids the former whole
    platform/collection rejection while also preventing a wall from masking
    its own visible top face.
    """
    fig, ax, width, height = _depth_projection_axis(gdf)
    try:
        top_depth = _top_face_depth_buffer(gdf, ax, width, height)
        wall_depth = _wall_depth_buffer(gdf, plateau_geoms, ax, width, height)
    finally:
        plt.close(fig)
    has_wall = np.isfinite(wall_depth)
    top_empty = ~np.isfinite(top_depth)
    keep = has_wall & (top_empty | (wall_depth < top_depth - 1e-6))
    return keep, top_depth, wall_depth


def render_wall_fragment_pass(gdf, plateau_geoms, panel_size=(7.2, 5.15)):
    """Rasterise only independently sorted physical sidewall fragments.

    No structural top face is added here.  The resulting alpha channel is a
    foreground wall mask: it can hide scientific content only where an actual
    rendered wall fragment occupies the same screen pixels.
    """
    fig = plt.figure(figsize=panel_size, dpi=COMPOSITOR_DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.patch.set_alpha(0)

    for ctx in sorted(ECR_ORDER, key=lambda c: CONTEXT_Z[c]):
        z = CONTEXT_Z[ctx] * Z_VISUAL_SCALE
        add_solid_plateau_wall_fragments(ax, plateau_geoms[ctx], z, ctx)

    zmax = max(CONTEXT_Z.values()) * Z_VISUAL_SCALE
    style_3d_axis(ax, gdf.total_bounds, zmax)
    rgba = rgba_from_figure(fig)
    plt.close(fig)
    return rgba


def render_fragment_depth_composite_panel(gdf, rivers, plateau_geoms, original_plateau_geoms, original_basin_outer, offsets, panel):
    """Preserve complete scientific tops, then mask only foreground walls.

    This is deliberately fragment-based rather than platform-based.  It does
    not reject dissolved plateaus or top-face collections wholesale: individual
    wall quads are depth-sorted in their own pass and their rasterised pixels
    alone may cover the scientific topography below.
    """
    scientific = render_scientific_top_pass(
        gdf, rivers, plateau_geoms, original_plateau_geoms,
        original_basin_outer, offsets, panel,
    )
    raw_walls = render_wall_fragment_pass(gdf, plateau_geoms)
    keep_mask, top_depth, wall_depth = fragment_depth_visible_wall_mask(gdf, plateau_geoms)
    walls = raw_walls.copy()
    # The z-buffer viewport exactly matches the composited raster viewport.
    walls[..., 3] = np.where(keep_mask, walls[..., 3], 0)
    composite = alpha_composite_rgba(scientific, walls)
    OCCLUSION_DEBUG_LAYERS[panel] = {
        "scientific": scientific,
        "raw_walls": raw_walls,
        "walls": walls,
        "composite": composite,
        "top_depth": top_depth,
        "wall_depth": wall_depth,
    }
    return composite


def render_composite_panel(gdf, rivers, plateau_geoms, original_plateau_geoms, original_basin_outer, offsets, panel):
    print(f"Task2 {panel}: fragment-wall depth-aware occlusion render")
    rgba = render_fragment_depth_composite_panel(
        gdf, rivers, plateau_geoms, original_plateau_geoms,
        original_basin_outer, offsets, panel,
    )
    Image.fromarray(rgba).save(OUT_DIR / f"Task2_{panel}_fragment_depth.png")
    return rgba


def draw_navigation_group(ax):
    ax.axis("off")
    ax.text(0.02,0.45,"Schematic separation; heights indicate EEQI rank (not to scale)",
            fontsize=NAV_SCALE_FONTSIZE,transform=ax.transAxes,ha="left",va="center")

def visible_callout_target(ctx, desired, crop_pad):
    # Project a representative interior point of a visible top face using
    # exactly the same camera and depth buffer as the indicator map.
    arr = np.asarray(img_b)
    mask = np.any(arr[..., :3] < 250,axis=2) & (arr[...,3]>3)
    ys,xs = np.where(mask)
    x0=max(0,int(xs.min())-crop_pad); x1=min(arr.shape[1],int(xs.max())+crop_pad+1)
    y0=max(0,int(ys.min())-crop_pad); y1=min(arr.shape[0],int(ys.max())+crop_pad+1)
    fig0,axis,w,h = _depth_projection_axis(render)
    try:
        depth=OCCLUSION_DEBUG_LAYERS["c"]["top_depth"]
        wall=OCCLUSION_DEBUG_LAYERS["c"]["wall_depth"]
        candidates=[]
        for _, row in render[render[DISPLAY_CONTEXT_COL]==ctx].iterrows():
            for poly in geom_parts(row.geometry):
                point=poly.representative_point()
                xy,z=_project_depth_vertices(axis,[(point.x,point.y,float(row["_z_render"])+TOP_EPS)],h)
                px,py=xy[0]; ix=int(px); iy=int(py)
                if not (x0+2<=ix<x1-2 and y0+2<=iy<y1-2): continue
                # Pixel-center projection discrepancy from rasterisation is
                # tolerated only within 0.002 camera-depth units.
                if not np.isfinite(depth[iy,ix]) or abs(float(depth[iy,ix])-float(z[0]))>0.002: continue
                if wall[iy,ix]<depth[iy,ix]-1e-6: continue
                frac=((px-x0+0.5)/(x1-x0),1-(py-y0+0.5)/(y1-y0))
                candidates.append((sum((a-b)**2 for a,b in zip(frac,desired)),int(row[HYDRO_COL]),str(row[DISPLAY_UNIT_COL]),frac,px,py,float(z[0])))
        if not candidates:
            raise RuntimeError(f"No visible interior callout anchor for {ctx}")
        _,hyd,unit,frac,px,py,z=min(candidates)
        CALLOUT_QA.append(dict(context=ctx,HydroID=hyd,display_unit=unit,crop_pad=crop_pad,
                              x_fraction=frac[0],y_fraction=frac[1],pixel_x=px,pixel_y=py,camera_depth=z))
        return frac
    finally:
        plt.close(fig0)

CALLOUT_QA=[]


def add_map_labels(ax, contexts=None, crop_pad=TOP_MAP_CROP_PAD):
    """
    V49.7.13 — all four ECR module callouts are anchored to panel b only.

    Important layout rule:
    - the arrow target always remains inside panel b;
    - the text box may extend slightly beyond the panel-b axes into the
      neighbouring a/c whitespace;
    - clip_on=False prevents the text/arrow from being cut at the axes frame;
    - no map image/camera/crop scaling is changed.

    The four text positions deliberately form two outside columns, leaving the
    central thematic map unobstructed and preventing callout–map overlap.
    """
    specs = {
        # context: (target_xy_in_b, text_xy_relative_to_b, horizontal_alignment)
        "Windbreak and sand fixation": (
            (0.350, 0.735), (-0.075, 0.865), "right"
        ),
        "Biodiversity conservation": (
            (0.245, 0.430), (-0.090, 0.345), "right"
        ),
        "Water-source conservation": (
            (0.745, 0.595), (1.075, 0.805), "left"
        ),
        "Soil and water conservation": (
            (0.630, 0.255), (1.075, 0.185), "left"
        ),
    }

    if contexts is None:
        contexts = [
            "Windbreak and sand fixation",
            "Biodiversity conservation",
            "Water-source conservation",
            "Soil and water conservation",
        ]

    for ctx in contexts:
        if ctx not in specs:
            continue

        target, txt, ha = specs[ctx]
        target = visible_callout_target(ctx, target, crop_pad)
        ann = ax.annotate(
            ECR_DISPLAY[ctx],
            xy=target,
            xytext=txt,
            xycoords="axes fraction",
            textcoords="axes fraction",
            ha=ha,
            va="center",
            fontsize=MAP_CALLOUT_FONTSIZE,
            fontweight="bold",
            linespacing=1.00,
            annotation_clip=False,
            clip_on=False,
            zorder=200,
            bbox=dict(
                facecolor="white",
                edgecolor="#D0D0D0",
                linewidth=0.55,
                alpha=0.96,
                boxstyle="round,pad=0.18",
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color=ECR_CONTEXT_COLORS[ctx],
                lw=1.12,
                shrinkA=4,
                shrinkB=4,
                mutation_scale=11.5,
                connectionstyle="arc3,rad=0.03",
            ),
        )
        # Matplotlib can otherwise clip the arrow patch even when Annotation
        # itself is allowed outside the axes.
        ann.set_clip_on(False)
        if ann.arrow_patch is not None:
            ann.arrow_patch.set_clip_on(False)


def add_panel_label(ax, label):
    ax.text(0.01, 0.99, f"({label})", transform=ax.transAxes, ha="left", va="top", fontsize=PANEL_TITLE_FONTSIZE, fontweight="bold")

# =============================================================================
# 7. D/E/F — FIVE-GROUP FORMAL RESULTS DISPLAY
# =============================================================================
# Panels d/e/f now show five formal groups: the four ECR contexts plus Non-ECR.
# Scientific basis remains one formal row per HydroID; a/b cartographic explode
# changes never alter these statistics.

BAR_DISPLAY = {
    "Water-source conservation": "Water source\nconservation",
    "Soil and water conservation": "Soil and water\nconservation",
    "Biodiversity conservation": "Biodiversity\nconservation",
    "Windbreak and sand fixation": "Windbreak\nand sand\nfixation",
    "Non-ECR": "Non-ECR",
}
D_SCATTER_COLORS = ECR_CONTEXT_COLORS.copy()
D_SCATTER_COLORS["Non-ECR"] = "#7D838A"


def _as_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _prepare_cd_five_groups(gdf_formal: gpd.GeoDataFrame):
    formal = gdf_formal[gdf_formal[FORMAL_CONTEXT_COL].isin(CD_ORDER)].copy()
    if len(formal) != 187:
        raise RuntimeError(f"Expected 187 formal HydroIDs, got {len(formal)}")

    formal[CONSTRAINT_COL] = formal[CONSTRAINT_COL].fillna("Undefined")
    formal[EEQI_FIELD] = pd.to_numeric(formal[EEQI_FIELD], errors="coerce")

    # ----- panel c -----
    comp = (
        formal.groupby([FORMAL_CONTEXT_COL, CONSTRAINT_COL])
        .size()
        .unstack(fill_value=0)
        .reindex(index=CD_ORDER, columns=CONSTRAINT_ORDER, fill_value=0)
    )
    comp_pct = comp.div(comp.sum(axis=1), axis=0) * 100.0
    comp_n = comp.sum(axis=1)

    # ----- panel d scatter + IQR -----
    dplot = formal.copy()
    dplot["relative_pct"] = pd.to_numeric(dplot[REL_SHARE_COL], errors="coerce") * 100.0
    dplot["absolute_value"] = pd.to_numeric(dplot[ABS_SHAP_COL], errors="coerce")
    dplot = dplot.dropna(subset=["relative_pct", "absolute_value"]).copy()

    # ----- inset: keep the V43 source-composition definition, but now add Non-ECR -----
    has_up = _as_bool_series(formal[HAS_UPSTREAM_COL])
    src = formal[has_up].copy()
    src[NEIGHBOR_NEG_COL] = pd.to_numeric(src[NEIGHBOR_NEG_COL], errors="coerce")
    src[UPSTREAM_NEG_COL] = pd.to_numeric(src[UPSTREAM_NEG_COL], errors="coerce")
    src["source_total"] = src[NEIGHBOR_NEG_COL] + src[UPSTREAM_NEG_COL]
    src = src[src["source_total"] > 0].copy()
    src["neighborhood_share"] = src[NEIGHBOR_NEG_COL] / src["source_total"]
    src["upstream_share"] = src[UPSTREAM_NEG_COL] / src["source_total"]
    source_medians = (
        src.groupby(FORMAL_CONTEXT_COL)[["neighborhood_share", "upstream_share"]]
        .median()
        .reindex(CD_ORDER)
    )

    return formal, comp, comp_pct, comp_n, dplot, src, source_medians


def load_fig8f_scope_data():
    nh = pd.read_csv(INPUT_DIR/"Fig8f_nonheadwater_plot.csv")
    hw = pd.read_csv(INPUT_DIR/"Fig8f_headwater_background.csv")
    universe = pd.read_csv(INPUT_DIR/"Fig8f_nonheadwater_universe.csv")
    summary = pd.read_csv(INPUT_DIR/"Fig8f_context_summary.csv").set_index("context").reindex(CD_ORDER)
    src = pd.read_csv(INPUT_DIR/"Fig8f_source_composition_summary.csv").set_index("final_conservation_context").reindex(CD_ORDER)
    if len(nh)!=89 or len(hw)!=89 or len(universe)!=90 or int(src.n_with_cross_boundary_signal.sum())!=88:
        raise RuntimeError("Fig.8f scope mismatch")
    if nh[HYDRO_COL].duplicated().any() or hw[HYDRO_COL].duplicated().any() or set(nh[HYDRO_COL])&set(hw[HYDRO_COL]):
        raise RuntimeError("Duplicate plot HydroID")
    if not _as_bool_series(nh[HAS_UPSTREAM_COL]).all() or _as_bool_series(hw[HAS_UPSTREAM_COL]).any():
        raise RuntimeError("Unexpected headwater scope")
    for frame in [nh,hw]:
        if frame[[REL_SHARE_COL,ABS_SHAP_COL]].isna().any().any(): raise RuntimeError("Invalid plot pair")
        frame["relative_pct"]=frame[REL_SHARE_COL]*100
        frame["absolute_value"]=frame[ABS_SHAP_COL]
    return nh,hw,summary,src,universe["conservation_context"].value_counts().to_dict()


def draw_panel_c(ax, gdf_formal):
    _, comp, comp_pct, comp_n, _, _, _ = _prepare_cd_five_groups(gdf_formal)

    x = np.arange(len(CD_ORDER))
    bottoms = np.zeros(len(CD_ORDER))
    for cls in CONSTRAINT_ORDER:
        vals = comp_pct[cls].values
        ax.bar(
            x, vals, bottom=bottoms, width=0.58,
            color=CONSTRAINT_COLORS[cls], edgecolor="white", linewidth=0.50,
        )
        bottoms += vals

    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Dominant negative constraint\ncomposition (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_DISPLAY[k] for k in CD_ORDER])
    ax.tick_params(axis="x", pad=BAR_XTICK_PAD)
    for lab in ax.get_xticklabels():
        lab.set_fontsize(BAR_XTICK_FONTSIZE)
        lab.set_linespacing(BAR_XTICK_LINESPACING)
        lab.set_ha("center")
    ax.grid(axis="y", color="#D9D9D9", ls="--", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, n in enumerate(comp_n.values):
        ax.text(i, 102, f"n = {int(n)}", ha="center", va="bottom", fontsize=N_COUNT_FONTSIZE)

    ax.set_title("")


def draw_panel_e(ax, gdf_formal):
    formal, _, _, _, _, _, _ = _prepare_cd_five_groups(gdf_formal)

    ind_comp = (
        formal.groupby([FORMAL_CONTEXT_COL, INDICATOR_GROUP_COL])
        .size()
        .unstack(fill_value=0)
        .reindex(index=CD_ORDER, columns=INDICATOR_ORDER, fill_value=0)
    )
    ind_pct = ind_comp.div(ind_comp.sum(axis=1), axis=0) * 100.0
    ind_n = ind_comp.sum(axis=1)

    x = np.arange(len(CD_ORDER))
    bottoms = np.zeros(len(CD_ORDER))
    for cls in INDICATOR_ORDER:
        vals = ind_pct[cls].values
        ax.bar(
            x, vals, bottom=bottoms, width=0.58,
            color=INDICATOR_COLORS[cls], edgecolor="white", linewidth=0.45,
        )
        bottoms += vals

    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Dominant negative indicator\ncomposition (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_DISPLAY[k] for k in CD_ORDER])
    ax.tick_params(axis="x", pad=BAR_XTICK_PAD)
    for lab in ax.get_xticklabels():
        lab.set_fontsize(BAR_XTICK_FONTSIZE)
        lab.set_linespacing(BAR_XTICK_LINESPACING)
        lab.set_ha("center")
    ax.grid(axis="y", color="#D9D9D9", ls="--", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, n in enumerate(ind_n.values):
        ax.text(i, 102, f"n = {int(n)}", ha="center", va="bottom", fontsize=N_COUNT_FONTSIZE)

    ax.set_title("")


def draw_panel_f(ax, gdf_formal):
    # Non-headwater universe 90; 89 complete pairs. Marginal summaries use valid n per variable; headwater reference only.
    dplot, headwater_background, context_summary, source_medians, _ = load_fig8f_scope_data()


    # Draw reference-only headwaters before all formal non-headwater marks.
    ax.scatter(
        headwater_background["relative_pct"].to_numpy(),
        headwater_background["absolute_value"].to_numpy(),
        s=15, facecolors="none", edgecolors="#383838", linewidths=0.65,
        alpha=0.52, zorder=1,
    )

    for ctx in CD_ORDER:
        p = dplot[dplot["conservation_context"] == ctx].copy()
        if len(p) == 0:
            continue
        xx = p["relative_pct"].to_numpy()
        yy = p["absolute_value"].to_numpy()

        ax.scatter(
            xx, yy,
            s=20, alpha=0.58,
            color=D_SCATTER_COLORS[ctx],
            edgecolors="none", zorder=3,
        )

        stats = context_summary.loc[ctx]
        xm = float(stats["median_relative_cross_boundary_share_pct"])
        x1 = float(stats["Q1_relative_cross_boundary_share_pct"])
        x3 = float(stats["Q3_relative_cross_boundary_share_pct"])
        ym = float(stats["median_absolute_cross_boundary_negative_SHAP"])
        y1 = float(stats["Q1_absolute_cross_boundary_negative_SHAP"])
        y3 = float(stats["Q3_absolute_cross_boundary_negative_SHAP"])

        if pd.notna(xm) and pd.notna(ym):
            ax.errorbar(
                xm, ym,
                xerr=[[xm - x1], [x3 - xm]],
                yerr=[[ym - y1], [y3 - ym]],
                fmt="o", ms=7.0, capsize=3,
                color=D_SCATTER_COLORS[ctx],
                mec="white", mew=0.8,
                elinewidth=1.00, zorder=5,
            )

    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.0015, CB_VMAX)
    ax.set_yticks(np.arange(0,0.076,0.015))
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Relative cross-boundary share (%)")
    ax.set_ylabel("Absolute cross-boundary\nnegative SHAP")
    ax.grid(color="#D9D9D9", ls="--", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("")

    ins = ax.inset_axes([0.600, 0.500, 0.390, 0.425])
    ypos = np.arange(len(CD_ORDER))
    nv = source_medians["median_neighborhood_share"].to_numpy() * 100.0
    uv = source_medians["median_upstream_share"].to_numpy() * 100.0

    NEIGHBOR_COLOR = "#D4A926"
    UPSTREAM_COLOR = "#7864A0"

    ins.barh(ypos, nv, color=NEIGHBOR_COLOR, height=0.50, edgecolor="white", lw=0.32)
    ins.barh(ypos, uv, left=nv, color=UPSTREAM_COLOR, height=0.50, edgecolor="white", lw=0.32)
    ins.set_yticks(ypos)
    ins.set_yticklabels(["Water source", "Soil & water", "Biodiversity", "Windbreak", "Non-ECR"])
    ins.invert_yaxis()
    ins.set_xlim(0, 100)
    ins.set_xticks([0, 50, 100])
    ins.set_xticklabels(["0%", "50%", "100%"], fontsize=INSET_TICK_FONTSIZE)
    ins.tick_params(axis="y", labelsize=INSET_TICK_FONTSIZE, length=0, pad=1)
    ins.set_title("Cross-boundary source composition", fontsize=INSET_TITLE_FONTSIZE, fontweight="bold", pad=4)

    for i, (a, b) in enumerate(zip(nv, uv)):
        if pd.notna(a) and a >= 18:
            ins.text(a / 2, i, f"{a:.1f}%", ha="center", va="center", fontsize=INSET_TEXT_FONTSIZE)
        if pd.notna(b) and b >= 20:
            ins.text(a + b / 2, i, f"{b:.1f}%", ha="center", va="center", fontsize=INSET_TEXT_FONTSIZE, color="white")

    for side in ["top", "right", "left"]:
        ins.spines[side].set_visible(False)

    ins.legend(
        handles=[
            Patch(facecolor=NEIGHBOR_COLOR, label="Neighborhood"),
            Patch(facecolor=UPSTREAM_COLOR, label="Cumulative upstream"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.50),
        ncol=2, frameon=False, fontsize=INSET_LEGEND_FONTSIZE,
        handlelength=1.08, columnspacing=0.68, handletextpad=0.36,
    )

    short = dict(zip(CD_ORDER, ["Water source", "Soil & water", "Biodiversity", "Windbreak", "Non-ECR"]))
    D_HANDLES = [
        Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=D_SCATTER_COLORS[c],
            markeredgecolor="none", markersize=7.0, label=short[c],
        )
        for c in CD_ORDER
    ]
    D_HANDLES.append(Line2D(
        [0], [0], marker="o", color="none", markerfacecolor="none",
        markeredgecolor="#383838", markeredgewidth=0.8, markersize=6.4,
        alpha=0.65, label="Headwater background",
    ))
    ax.legend(
        handles=D_HANDLES,
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=3, frameon=False, fontsize=PANEL_F_LEGEND_FONTSIZE,
        columnspacing=0.96, handletextpad=0.46, borderaxespad=0.0,
    )

# =============================================================================
# 8. LOAD / AUDIT
# =============================================================================
print("Reading display layer:", V43_GPKG)
gdf_display = read_vector(V43_GPKG)
print("Reading rivers:", RIVER_GPKG)
rivers = read_vector(RIVER_GPKG)
if rivers.crs != gdf_display.crs:
    rivers = rivers.to_crs(gdf_display.crs)

# V49.5.4 FINAL: use the official river shapefile and audit its identity field.
rivers, RIVER_IDENTITY_FIELD, RIVER_AUDIT = detect_river_identity(rivers)
RIVER_AUDIT.to_csv(
    OUT_DIR / "Fig8_V49_7_8_river_identity_QA.csv",
    index=False, encoding="utf-8-sig"
)

# Old vector attributes are not scientific authority. Only retain display
# identifiers and geometry, after reconciling formal context against new data.
new_formal=pd.read_csv(INPUT_DIR/"Fig8_formal_187.csv")
if len(new_formal)!=187 or new_formal[HYDRO_COL].nunique()!=187:
    raise RuntimeError("Formal new input mismatch")
old_context=gdf_display[[HYDRO_COL,FORMAL_CONTEXT_COL]].drop_duplicates()
chk=old_context.merge(new_formal[[HYDRO_COL,FORMAL_CONTEXT_COL]],on=HYDRO_COL,suffixes=("_old","_new"),validate="1:1")
if len(chk)!=187 or not chk[FORMAL_CONTEXT_COL+"_old"].eq(chk[FORMAL_CONTEXT_COL+"_new"]).all():
    raise RuntimeError("Formal context mismatch")
gdf_display=gdf_display[[HYDRO_COL,DISPLAY_CONTEXT_COL,DISPLAY_UNIT_COL,"geometry"]].merge(new_formal,on=HYDRO_COL,how="left",validate="m:1")
if len(gdf_display)!=189 or gdf_display[FORMAL_CONTEXT_COL].isna().any():
    raise RuntimeError("Display join failure")


print("Reading dominant-negative indicator layer from:", INDICATOR_ROOT)
indicator_df, INDICATOR_SOURCE = load_indicator_source(INDICATOR_ROOT)
print("INDICATOR_SOURCE =", INDICATOR_SOURCE)
print("INDICATOR_GROUP_COUNTS =", indicator_df[INDICATOR_GROUP_COL].value_counts().reindex(INDICATOR_ORDER, fill_value=0).to_dict())

# Join by formal HydroID.  The same indicator category is inherited by any
# display-only split part, so the indicator map never alters geometry or model results.
gdf_display = gdf_display.merge(indicator_df, on=HYDRO_COL, how="left", validate="m:1")
if gdf_display[INDICATOR_GROUP_COL].isna().any():
    miss_ids = sorted(gdf_display.loc[gdf_display[INDICATOR_GROUP_COL].isna(), HYDRO_COL].unique().tolist())
    raise RuntimeError(f"Indicator join missing HydroIDs: {miss_ids}")

gdf_formal = build_formal_table_from_display(gdf_display)
if len(gdf_formal) != 187:
    raise RuntimeError(f"Expected 187 formal HydroIDs, got {len(gdf_formal)}")

CONTEXT_Z, HEIGHT_AUDIT = compute_context_z_from_formal(gdf_formal)
print(HEIGHT_AUDIT.to_string(index=False))
print("NON_ECR_USED_FOR_HEIGHT_CALCULATION = NO")


# H136 partition is part of the accepted cartographic contract, not optional.
h136=read_vector(H136_PARTITION_GPKG)
parent=gdf_display[gdf_display[HYDRO_COL]==136]
if len(parent)!=1 or len(h136)!=2 or h136.crs!=gdf_display.crs:
    raise RuntimeError("H136 partition mismatch")
rows=[]
for _,p in h136.iterrows():
    nr=parent.iloc[0].copy()
    nr["geometry"]=p.geometry
    nr[DISPLAY_UNIT_COL]=p[DISPLAY_UNIT_COL]
    nr[DISPLAY_CONTEXT_COL]=p[DISPLAY_CONTEXT_COL]
    rows.append(nr)
gdf_display=gpd.GeoDataFrame(pd.concat([gdf_display[gdf_display[HYDRO_COL]!=136],gpd.GeoDataFrame(rows,geometry="geometry",crs=gdf_display.crs)],ignore_index=True),geometry="geometry",crs=gdf_display.crs)
if len(gdf_display)!=190 or gdf_display[HYDRO_COL].nunique()!=187 or gdf_display[DISPLAY_UNIT_COL].duplicated().any():
    raise RuntimeError("Display partition reconciliation failed")


gdf_display, host_qa = assign_non_ecr_height_hosts(gdf_display)
gdf_display["_z_scientific"] = gdf_display["_height_context"].map(CONTEXT_Z).astype(float)
gdf_display["_z_render"] = gdf_display["_z_scientific"] * Z_VISUAL_SCALE

# Rendering copy only. Scientific/formal data remain untouched.
render_original = gdf_display.copy()
render_original["geometry"] = render_original.geometry.simplify(RENDER_SIMPLIFY_M, preserve_topology=True).apply(make_valid)

# Build the four original physical plateaus BEFORE exploded-view movement.
original_plateaus = build_height_plateaus(render_original)
original_basin_outer = build_original_basin_outer_boundary(original_plateaus)
EXPLODE_OFFSETS, controlled_plateaus, EXPLODE_PAIR_QA, EXPLODE_SUMMARY = controlled_explode_offsets(
    original_plateaus, render_original.total_bounds
)

# Move all display units by their height host. Non-ECR therefore follows its host.
render = apply_explode_offsets(render_original, EXPLODE_OFFSETS)
# Rebuild from moved display units so the top-face drape and physical solids are
# guaranteed to use the identical exploded geometry.
plateaus = build_height_plateaus(render)

# Rivers remain in original coordinates here. They are clipped to each original
# plateau and translated only during rendering, which preserves topological alignment.
rivers_render = rivers.copy()
rivers_render["geometry"] = rivers_render.geometry.simplify(max(50, RENDER_SIMPLIFY_M*.45), preserve_topology=True)

print("PHYSICAL_PLATEAUS =", list(plateaus.keys()))
print("N_PHYSICAL_PLATEAUS =", len(plateaus))
print("N_DISPLAY_UNITS =", len(gdf_display))
print("N_FORMAL_HYDROID =", len(gdf_formal))
print("EXPLODE_ENABLED =", EXPLODE_ENABLED)
print("TARGET_GAP_REL_DEFAULT =", TARGET_GAP_REL)
print("PAIR_TARGET_GAP_REL =", {tuple(sorted(k)): v for k, v in PAIR_TARGET_GAP_REL.items()})
print("ORIGINAL_CONTACT_REL =", ORIGINAL_CONTACT_REL)
print("EXPLODE_DIRECTION_DEG =", EXPLODE_DIRECTION_DEG)
print("EXPLODE_MULTIPLIER =", EXPLODE_MULTIPLIER)
print("EXPLODE_SUMMARY =", EXPLODE_SUMMARY)
print("EXPLODE_OFFSETS =", {k: tuple(round(vv, 3) for vv in v) for k, v in EXPLODE_OFFSETS.items()})

# =============================================================================
# 9. RENDER A/B/C COMPOSITES
# =============================================================================
img_a = render_composite_panel(render, rivers_render, plateaus, original_plateaus, original_basin_outer, EXPLODE_OFFSETS, "a")
# Swap b/c display order: panel b now shows the indicator map; panel c shows SHAP.
img_b = render_composite_panel(render, rivers_render, plateaus, original_plateaus, original_basin_outer, EXPLODE_OFFSETS, "c")
img_c = render_composite_panel(render, rivers_render, plateaus, original_plateaus, original_basin_outer, EXPLODE_OFFSETS, "b")


def save_occlusion_debug_strip(layer_name, filename, alpha_mask=False):
    """Save displayed a/b/c debug layers in the same order as the figure."""
    panel_order = ("a", "c", "b")
    tiles = []
    for panel in panel_order:
        arr = OCCLUSION_DEBUG_LAYERS[panel][layer_name]
        if alpha_mask:
            alpha = arr[..., 3]
            arr = np.stack([alpha, alpha, alpha, np.full_like(alpha, 255)], axis=-1)
        else:
            base = Image.new("RGBA", (arr.shape[1], arr.shape[0]), (255, 255, 255, 255))
            arr = np.asarray(Image.alpha_composite(base, Image.fromarray(arr, mode="RGBA")))
        tiles.append(Image.fromarray(arr, mode="RGBA"))
    width = sum(tile.width for tile in tiles)
    height = max(tile.height for tile in tiles)
    strip = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    xpos = 0
    for tile in tiles:
        strip.alpha_composite(tile, (xpos, 0))
        xpos += tile.width
    strip.convert("RGB").save(OUT_DIR / filename)


save_occlusion_debug_strip("walls", "structure_only.png")
save_occlusion_debug_strip("composite", "depth_composited_scientific.png")
save_occlusion_debug_strip("walls", "depth_mask_debug.png", alpha_mask=True)

# =============================================================================
# 9b. TASK 3 STEP 1 — SPATIAL PANELS ONLY
# =============================================================================
# This preview is deliberately isolated from the lower statistical panels. It
# uses the same rendered a/b/c images, camera, geometry, and depth-aware
# visibility as the final figure, so the Step 1 gate cannot alter d/e/f.
step1_fig = plt.figure(figsize=(20.0, 6.2))
step1_grid = step1_fig.add_gridspec(1, 3, wspace=0.018)
step1_axes = [step1_fig.add_subplot(step1_grid[0, i]) for i in range(3)]
# Panel b is drawn last/highest only to keep its outside callout text visible
# across neighbouring axes. This does NOT alter any map extent or scaling.
step1_axes[0].set_zorder(1)
step1_axes[2].set_zorder(1)
step1_axes[1].set_zorder(5)
for ax, image, title, label in zip(
    step1_axes,
    (img_a, img_b, img_c),
    ("Dominant negative constraint class", "Dominant negative constraint indicator", "Absolute cross-boundary negative SHAP"),
    ("a", "b", "c"),
):
    show_spatial_panel(ax, image, title, label, crop_pad=22)
# All four module callouts are shown on panel b only; text may spill into
# neighbouring whitespace without changing any spatial-panel scaling.
add_map_labels(step1_axes[1],crop_pad=22)
step1_png = OUT_DIR / "Fig8_TASK3_step1_abc_only_preview.png"
step1_pdf = OUT_DIR / "Fig8_TASK3_step1_abc_only_preview.pdf"
step1_fig.savefig(step1_png, dpi=DPI, bbox_inches="tight")
step1_fig.savefig(step1_pdf, dpi=DPI, bbox_inches="tight")
plt.close(step1_fig)
pd.DataFrame(CALLOUT_QA).to_csv(OUT_DIR/"callout_anchor_QA.csv",index=False)
if STEP1_ONLY:
    raise SystemExit(0)



# =============================================================================
# 10. FINAL FIGURE — V49.7.1 publication layout polish
# =============================================================================
fig = plt.figure(figsize=FIGSIZE)

# Six-band layout: maps, dedicated navigation, legends, separator gap, bottom
# title band, and bottom plots. This prevents typography from competing with
# legends or statistics.
outer = fig.add_gridspec(
    6, 1,
    height_ratios=[1.84, 0.16, 0.78, 0.14, 0.34, 1.02],
    hspace=0.10,
)

# -----------------------------------------------------------------------------
# Top row: three spatial panels
# a -> d, b -> e, c -> f
# -----------------------------------------------------------------------------
top = outer[0, 0].subgridspec(1, 3, wspace=0.008)
ax_a = fig.add_subplot(top[0, 0])
ax_b = fig.add_subplot(top[0, 1])
ax_c = fig.add_subplot(top[0, 2])

# Draw panel b above a/c so its non-clipped annotation text can occupy the
# neighbouring white space and remain visible. Axes geometry itself is unchanged.
ax_a.set_zorder(1)
ax_c.set_zorder(1)
ax_b.set_zorder(5)

show_spatial_panel(
    ax_a, img_a,
    "Dominant negative constraint class", "a",
    crop_pad=TOP_MAP_CROP_PAD,
)
show_spatial_panel(
    ax_b, img_b,
    "Dominant negative constraint indicator", "b",
    crop_pad=TOP_MAP_CROP_PAD,
)
show_spatial_panel(
    ax_c, img_c,
    "Absolute cross-boundary negative SHAP", "c",
    crop_pad=TOP_MAP_CROP_PAD,
)

# V49.7.9: all four ECR module labels are anchored to panel b.
# Their text boxes can extend into neighbouring a/c whitespace (clip_on=False)
# so the thematic map remains unobstructed.  a-c raster scaling is unchanged.
add_map_labels(ax_b)

# Navigation group sits outside the map body, in the panel-a column only.
nav_grid = outer[1, 0].subgridspec(1, 3, wspace=0.008)
ax_nav_a = fig.add_subplot(nav_grid[0, 0])
ax_nav_b = fig.add_subplot(nav_grid[0, 1])
ax_nav_c = fig.add_subplot(nav_grid[0, 2])
draw_navigation_group(ax_nav_a)
ax_nav_b.axis("off")
ax_nav_c.axis("off")

# -----------------------------------------------------------------------------
# Shared legend band.  Each column now corresponds to the spatial panel above:
# (a) constraint class; (b) indicator + ECR context; (c) rivers + SHAP colourbar.
# -----------------------------------------------------------------------------
leg_grid = outer[2, 0].subgridspec(
    2, 3,
    height_ratios=[0.54, 0.46],
    width_ratios=[1.08, 1.66, 0.88],
    hspace=0.085,
    wspace=0.070,
)

ax_leg_cls = fig.add_subplot(leg_grid[0, 0])
ax_leg_ind = fig.add_subplot(leg_grid[0, 1])
ax_leg_ctx = fig.add_subplot(leg_grid[1, 1])
ax_leg_riv = fig.add_subplot(leg_grid[0, 2])
ax_leg_cb  = fig.add_subplot(leg_grid[1, 2])

for _ax in [ax_leg_cls, ax_leg_ctx, ax_leg_riv, ax_leg_ind, ax_leg_cb]:
    _ax.axis("off")

# ----- a / d legend: dominant negative constraint class -----
constraint_handles = [
    Patch(
        facecolor=CONSTRAINT_COLORS[k],
        edgecolor="#555555",
        lw=0.30,
        label=CONSTRAINT_DISPLAY[k],
    )
    for k in CONSTRAINT_ORDER
]
leg1 = ax_leg_cls.legend(
    handles=constraint_handles,
    loc="center left",
    bbox_to_anchor=(0.00, 0.62),
    ncol=2,
    frameon=False,
    title="Dominant negative constraint class",
    title_fontsize=LEGEND_TITLE_FONTSIZE,
    fontsize=LEGEND_FONTSIZE,
    columnspacing=0.88,
    handlelength=1.02,
    handletextpad=0.38,
    borderaxespad=0.0,
    labelspacing=0.52,
)
leg1._legend_box.align = "left"
ax_leg_cls.add_artist(leg1)

# ----- common structural legend -----
ctx_handles = []
for c in STRUCTURE_ORDER:
    ctx_handles.append(
        Patch(
            facecolor=context_legend_face(c),
            edgecolor=context_boundary_color(c),
            lw=1.15 if c == "Non-ECR" else 1.25,
            label=c.replace("Water-source","Water source"),
        )
    )
leg2 = ax_leg_ctx.legend(
    handles=ctx_handles,
    loc="center left",
    bbox_to_anchor=(0.01, 0.63),
    ncol=3,
    frameon=False,
    title="Ecological Conservation Redline (ECR) context",
    title_fontsize=LEGEND_TITLE_FONTSIZE,
    fontsize=LEGEND_FONTSIZE,
    columnspacing=0.78,
    handlelength=1.00,
    handletextpad=0.36,
    borderaxespad=0.0,
    labelspacing=0.42,
)
leg2._legend_box.align = "left"
ax_leg_ctx.add_artist(leg2)

# ----- common river legend -----
river_handles = [
    Line2D([0], [0], color=RIVER_COLORS[k], lw=1.90, label=k)
    for k in RIVER_ORDER
]
leg3 = ax_leg_riv.legend(
    handles=river_handles,
    loc="center left",
    bbox_to_anchor=(0.01, 0.60),
    ncol=2,
    frameon=False,
    title="Major rivers",
    title_fontsize=LEGEND_TITLE_FONTSIZE,
    fontsize=LEGEND_FONTSIZE,
    columnspacing=0.82,
    handlelength=1.30,
    handletextpad=0.40,
    borderaxespad=0.0,
    labelspacing=0.42,
)
leg3._legend_box.align = "left"
ax_leg_riv.add_artist(leg3)

# ----- b / e legend: dominant negative constraint indicator -----
indicator_handles = [
    Patch(
        facecolor=INDICATOR_COLORS[k],
        edgecolor="#FFFFFF",
        lw=0.45,
        label=k,
    )
    for k in INDICATOR_ORDER
]
leg4 = ax_leg_ind.legend(
    handles=indicator_handles,
    loc="center left",
    bbox_to_anchor=(0.13, 0.62),
    ncol=5,
    frameon=False,
    title="Dominant negative constraint indicator",
    title_fontsize=LEGEND_TITLE_FONTSIZE,
    fontsize=LEGEND_FONTSIZE,
    columnspacing=0.78,
    handlelength=1.02,
    handletextpad=0.40,
    borderaxespad=0.0,
    labelspacing=0.48,
)
leg4._legend_box.align = "left"
ax_leg_ind.add_artist(leg4)

# ----- c / f colour bar: absolute cross-boundary negative SHAP -----
# Keep the label ABOVE the bar so it cannot collide with the panel-f title.
cbax = ax_leg_cb.inset_axes([0.03, 0.27, 0.95, 0.46])
sm = mpl.cm.ScalarMappable(
    norm=Normalize(CB_VMIN, CB_VMAX),
    cmap=CB_CMAP,
)
sm.set_array([])
cb = fig.colorbar(sm, cax=cbax, orientation="horizontal")
cb.ax.xaxis.set_label_position("top")
cb.set_label(
    "Absolute cross-boundary negative SHAP",
    fontsize=COLORBAR_LABEL_FONTSIZE,
    labelpad=3,
)
cb.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE, pad=1)
cb.outline.set_linewidth(0.75)

# One continuous separator between the spatial/legend block and statistics.
# Drawing it on all five legend axes gives a visually continuous rule without
# adding a new absolute-position axes.
for _ax in [ax_leg_cls, ax_leg_ctx, ax_leg_riv, ax_leg_ind, ax_leg_cb]:
    _ax.plot(
        [0.0, 1.0], [0.015, 0.015],
        transform=_ax.transAxes,
        color="#8A8A8A",
        lw=0.62,
        clip_on=False,
    )

# -----------------------------------------------------------------------------
# Bottom title band and three statistics aligned directly below a/b/c
# -----------------------------------------------------------------------------
title_band = outer[4, 0].subgridspec(1, 3, wspace=0.16)
title_axes = [fig.add_subplot(title_band[0, i]) for i in range(3)]
for axis in title_axes:
    axis.axis("off")
title_specs = [
    (
        title_axes[0], "d",
        "Constraint profiles across ECR functional contexts\nand Non-ECR subwatersheds",
        -0.080,
    ),
    (
        title_axes[1], "e",
        "Indicator profiles across ECR functional contexts\nand Non-ECR subwatersheds",
        0.055,
    ),
    (
        title_axes[2], "f",
        "Relative vs absolute cross-boundary constraints",
        0.000,
    ),
]
for axis, label, title, xpos in title_specs:
    axis.text(
        xpos, 0.15, f"({label})  {title}",
        transform=axis.transAxes,
        ha="left", va="bottom",
        fontsize=PANEL_TITLE_FONTSIZE,
        fontweight="bold",
        linespacing=1.02,
        clip_on=False,
    )
bot = outer[5, 0].subgridspec(
    1, 3,
    width_ratios=[1.0, 1.0, 1.0],
    wspace=0.14,
)
ax_d = fig.add_subplot(bot[0, 0])
ax_e = fig.add_subplot(bot[0, 1])
ax_f = fig.add_subplot(bot[0, 2])

draw_panel_c(ax_d, gdf_formal)  # constraint profiles: corresponds to panel a
draw_panel_e(ax_e, gdf_formal)  # indicator profiles: corresponds to panel b
draw_panel_f(ax_f, gdf_formal)  # cross-boundary diagnostics: corresponds to panel c

# =============================================================================
# 11. SAVE + QA
# =============================================================================
PNG_OUT = OUT_DIR / "Fig8_final.png"
PDF_OUT = OUT_DIR / "Fig8_final.pdf"
SVG_OUT = OUT_DIR / "Fig8_final.svg"
HEIGHT_AUDIT.to_csv(OUT_DIR/"height_QA.csv",index=False)
host_qa.to_csv(OUT_DIR/"nonECR_height_host_QA.csv",index=False)
EXPLODE_PAIR_QA.assign(**EXPLODE_SUMMARY).to_csv(OUT_DIR/"adaptive_clearance_QA.csv",index=False)
pd.DataFrame(CALLOUT_QA).to_csv(OUT_DIR/"callout_anchor_QA.csv",index=False)
# Verify counts actually used by plotted bars against the prepared CSVs.
actual_d=pd.crosstab(gdf_formal[FORMAL_CONTEXT_COL],gdf_formal[CONSTRAINT_COL]).reindex(index=CD_ORDER,columns=CONSTRAINT_ORDER,fill_value=0)
actual_e=pd.crosstab(gdf_formal[FORMAL_CONTEXT_COL],gdf_formal[INDICATOR_GROUP_COL]).reindex(index=CD_ORDER,columns=INDICATOR_ORDER,fill_value=0)
for actual,file in [(actual_d,"Fig8d_constraint_counts.csv"),(actual_e,"Fig8e_indicator_counts.csv")]:
    expected=pd.read_csv(INPUT_DIR/file,index_col=0)
    if not np.array_equal(actual.to_numpy(),expected.to_numpy()) or list(actual.index)!=list(expected.index) or list(actual.columns)!=list(expected.columns):
        raise RuntimeError(f"Plotted composition differs from {file}")
actual_d.to_csv(OUT_DIR/"rendered_d_counts.csv"); actual_e.to_csv(OUT_DIR/"rendered_e_counts.csv")
fig.savefig(PNG_OUT,dpi=DPI,bbox_inches="tight")
if SAVE_VECTOR:
    fig.savefig(PDF_OUT,bbox_inches="tight")
    fig.savefig(SVG_OUT,bbox_inches="tight")
plt.close(fig)
nh,hw,summary,source,counts=load_fig8f_scope_data()
import json
qa=dict(status="RENDER_COMPLETE_VISUAL_REVIEW_REQUIRED",n_display=len(gdf_display),n_formal=len(gdf_formal),
        n_nonheadwater_universe=sum(counts.values()),n_nonheadwater_plot=len(nh),n_headwater_plot=len(hw),
        n_source_composition=int(source.n_with_cross_boundary_signal.sum()),plot_jitter=False,
        context_heights=CONTEXT_Z,indicator_groups=INDICATOR_ORDER,cartography="rank_only_not_to_scale",
        visual_review="PENDING",matplotlib=mpl.__version__,geopandas=gpd.__version__)
(OUT_DIR/"RENDER_QA.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8")
print(json.dumps(qa,indent=2))


