"""Statistical plotting functions and palettes copied from R12C accepted renderer.
Only layout coordinates, font sizes and legends are adapted in draw_panel_f.
Tables, counts, medians, quartiles, scopes, and colors are unchanged.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INPUT_DIR: Path
Z_VISUAL_SCALE = 2.4
CB_VMIN, CB_VMAX = 0.0, 0.075
PANEL_TITLE_FONTSIZE = 15.4

LEGEND_TITLE_FONTSIZE = 11.8

LEGEND_FONTSIZE = 11.0

COLORBAR_LABEL_FONTSIZE = 11.0

COLORBAR_TICK_FONTSIZE = 10.0

N_COUNT_FONTSIZE = 10.5

INSET_TITLE_FONTSIZE = 9.0

INSET_TICK_FONTSIZE = 8.8

INSET_TEXT_FONTSIZE = 8.6

INSET_LEGEND_FONTSIZE = 8.5

PANEL_F_LEGEND_FONTSIZE = 9.8

BAR_XTICK_FONTSIZE = 9.2

BAR_XTICK_LINESPACING = 0.92

BAR_XTICK_PAD = 2.5

TOP_MAP_CROP_PAD = 12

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

INDICATOR_ORDER = []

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

def _prepare_cd_five_groups(gdf_formal: pd.DataFrame):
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

    ins = ax.inset_axes([0.610, 0.610, 0.370, 0.300])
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
        loc="lower center", bbox_to_anchor=(0.5, -0.43),
        ncol=2, frameon=False, fontsize=8.0,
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
