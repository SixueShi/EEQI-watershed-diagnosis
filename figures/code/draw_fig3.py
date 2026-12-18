# -*- coding: utf-8 -*-

"""Fig. 3 — final R11 reference. Historical narrow layout, updated PC1/PC2, external evaluation and terminology. Input/output paths supplied by run_R12A.py."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba

from scipy import stats
from scipy.stats import chi2


# ============================================================
# 0. PATHS
# ============================================================

import os
from matplotlib import font_manager, patheffects
ZIP_PATH = Path(os.environ["EEQI_FIG_INPUT"]) / "Fig3_source_data.zip"
OUTPUT_DIR = Path(os.environ["EEQI_FIG_OUTPUT"])

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ZIP_INNER_DIR = "FIG3_source_data"

BASENAME = "Fig3_final"

DPI = 600


# ============================================================
# 1. FINAL PUBLICATION PALETTE
# ============================================================

PALETTE = {

    # Major drainage systems
    "main_liao": "#4F7092",
    "hun_taizi": "#C66F5B",

    # External-reference panels
    "cheq": "#705C9D",
    "eqi": "#748642",

    # Module dimensions
    "landscape": "#2F7D70",
    "ecological": "#4E7282",
    "environmental": "#B57D22",
    "socioeconomic": "#9D5948",

    # Neutral
    "text": "#202020",
    "axis": "#484848",
    "zero": "#707070",
    "grid": "#E3E1DD",
}


DIM_COLORS = {

    "Landscape configuration":
        PALETTE["landscape"],

    "Ecological functioning":
        PALETTE["ecological"],

    "Environmental quality":
        PALETTE["environmental"],

    "Socioeconomic activity":
        PALETTE["socioeconomic"],
}


SYSTEM_COLORS = {

    "Hun–Taizi River system":
        PALETTE["hun_taizi"],

    "Main Liao River system":
        PALETTE["main_liao"],
}


# ============================================================
# 2. LOADING LABEL OFFSETS
# ============================================================

LABEL_OFFSETS = {

    "Pat_ESS":
        (0.035, 0.030),

    "Pat_PSS":
        (-0.080, -0.100),

    "Pat_LSS":
        (-0.050, 0.050),

    "Pat_LanS":
        (-0.075, 0.084),

    "Pro_EcoS":
        (0.030, -0.020),

    "Pro_EnvS":
        (0.025, 0.025),

    "Pro_SES":
        (0.055, 0.030),
}


# ============================================================
# 3. GLOBAL STYLE
# ============================================================

mpl.rcParams.update({

    "font.family": "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans",

    # Large enough for Word reduction
    "font.size": 11.2,

    "axes.titlesize": 13.0,
    "axes.labelsize": 12.0,

    "xtick.labelsize": 10.3,
    "ytick.labelsize": 10.3,

    "legend.fontsize": 9.2,

    "axes.linewidth": 0.9,

    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,

    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,

    "axes.unicode_minus": True,

    # Editable vector fonts
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# ============================================================
# 4. READ FORMAL DATA DIRECTLY FROM ZIP
# ============================================================

def read_zip_csv(zip_file, inner_filename):

    with zipfile.ZipFile(zip_file, "r") as zf:

        with zf.open(inner_filename) as f:

            return pd.read_csv(
                f,
                encoding="utf-8-sig"
            )


def load_data():

    if not ZIP_PATH.exists():

        raise FileNotFoundError(
            f"\nZIP file not found:\n{ZIP_PATH}"
        )

    required_files = [

        "Fig3a_stage2_scores.csv",
        "Fig3a_stage2_loadings.csv",
        "Fig3a_stage2_variance.csv",
        "Fig3b_EEQI_CHEQ_source.csv",
        "Fig3c_EEQI_EQI_source.csv",
    ]

    with zipfile.ZipFile(
        ZIP_PATH,
        "r"
    ) as zf:

        zip_names = set(
            zf.namelist()
        )

        missing = []

        for filename in required_files:

            full_name = (
                f"{ZIP_INNER_DIR}/"
                f"{filename}"
            )

            if full_name not in zip_names:

                missing.append(
                    full_name
                )

        if missing:

            print("\nZIP contents:")

            for name in sorted(zip_names):

                print(
                    "  ",
                    name
                )

            raise FileNotFoundError(
                "\nMissing required ZIP members:\n"
                +
                "\n".join(
                    missing
                )
            )

    data = {

        "scores":
            read_zip_csv(
                ZIP_PATH,
                f"{ZIP_INNER_DIR}/"
                f"Fig3a_stage2_scores.csv"
            ),

        "loadings":
            read_zip_csv(
                ZIP_PATH,
                f"{ZIP_INNER_DIR}/"
                f"Fig3a_stage2_loadings.csv"
            ),

        "variance":
            read_zip_csv(
                ZIP_PATH,
                f"{ZIP_INNER_DIR}/"
                f"Fig3a_stage2_variance.csv"
            ),

        "cheq":
            read_zip_csv(
                ZIP_PATH,
                f"{ZIP_INNER_DIR}/"
                f"Fig3b_EEQI_CHEQ_source.csv"
            ),

        "eqi":
            read_zip_csv(
                ZIP_PATH,
                f"{ZIP_INNER_DIR}/"
                f"Fig3c_EEQI_EQI_source.csv"
            ),
    }

    print(
        "\nFig. 3 formal source data loaded successfully."
    )

    return data


# ============================================================
# 5. FORMAL QA
# ============================================================

def qa(data):

    scores = data["scores"]
    loadings = data["loadings"]
    variance = data["variance"]
    cheq = data["cheq"]
    eqi = data["eqi"]

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    requirements = [

        (
            scores,
            [
                "HydroID",
                "drainage_system",
                "PC1",
                "PC2",
                "EEQI",
            ],
            "Fig3a_stage2_scores.csv"
        ),

        (
            loadings,
            [
                "module",
                "dimension",
                "PC1_loading",
                "PC2_loading",
            ],
            "Fig3a_stage2_loadings.csv"
        ),

        (
            variance,
            [
                "PC",
                "explained_variance_percent",
                "cumulative_variance_percent",
            ],
            "Fig3a_stage2_variance.csv"
        ),

        (
            cheq,
            [
                "HydroID",
                "EEQI",
                "CHEQ_2020",
            ],
            "Fig3b_EEQI_CHEQ_source.csv"
        ),

        (
            eqi,
            [
                "HydroID",
                "EEQI",
                "EQI_2020",
            ],
            "Fig3c_EEQI_EQI_source.csv"
        ),
    ]

    for (
        df,
        required,
        filename
    ) in requirements:

        missing = [
            col
            for col in required
            if col not in df.columns
        ]

        if missing:

            raise KeyError(
                f"\nMissing columns in {filename}:\n"
                f"{missing}\n\n"
                f"Available columns:\n"
                f"{list(df.columns)}"
            )

    # --------------------------------------------------------
    # n = 187
    # --------------------------------------------------------

    if len(scores) != 187:

        raise AssertionError(
            f"Stage-2 score rows = "
            f"{len(scores)}, expected 187."
        )

    if scores["HydroID"].nunique() != 187:

        raise AssertionError(
            "HydroID is not unique."
        )

    if len(cheq) != 187:

        raise AssertionError(
            f"CHEQ rows = "
            f"{len(cheq)}, expected 187."
        )

    if len(eqi) != 187:

        raise AssertionError(
            f"EQI rows = "
            f"{len(eqi)}, expected 187."
        )

    # --------------------------------------------------------
    # Major drainage systems
    # --------------------------------------------------------

    counts = (
        scores[
            "drainage_system"
        ]
        .value_counts()
        .to_dict()
    )

    main_liao_n = int(
        counts.get(
            "Main Liao River system",
            0
        )
    )

    hun_taizi_n = int(
        counts.get(
            "Hun–Taizi River system",
            counts.get(
                "Hun-Taizi River system",
                0
            )
        )
    )

    if main_liao_n != 114:

        raise AssertionError(
            f"Main Liao n = "
            f"{main_liao_n}, expected 114."
        )

    if hun_taizi_n != 73:

        raise AssertionError(
            f"Hun–Taizi n = "
            f"{hun_taizi_n}, expected 73."
        )

    # --------------------------------------------------------
    # Stage-2 PC1 = EEQI
    # --------------------------------------------------------

    if not np.allclose(
        scores["PC1"],
        scores["EEQI"],
        atol=1e-10
    ):

        raise AssertionError(
            "EEQI is not identical "
            "to Stage-2 PC1."
        )

    # --------------------------------------------------------
    # Stage-2 explained variance
    # --------------------------------------------------------

    variance_tmp = variance.copy()

    variance_tmp["PC"] = (
        variance_tmp["PC"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    pc1_rows = variance_tmp.loc[
        variance_tmp["PC"] == "PC1"
    ]

    pc2_rows = variance_tmp.loc[
        variance_tmp["PC"] == "PC2"
    ]

    if len(pc1_rows) != 1:

        raise AssertionError(
            "PC1 must occur exactly once."
        )

    if len(pc2_rows) != 1:

        raise AssertionError(
            "PC2 must occur exactly once."
        )

    pc1_var = float(
        pc1_rows.iloc[0][
            "explained_variance_percent"
        ]
    )

    pc2_var = float(
        pc2_rows.iloc[0][
            "explained_variance_percent"
        ]
    )

    if not np.isclose(
        pc1_var,
        74.40413243612973,
        atol=1e-5
    ):

        raise AssertionError(
            f"PC1 variance mismatch: {pc1_var}"
        )

    if not np.isclose(
        pc2_var,
        13.983078109474573,
        atol=1e-5
    ):

        raise AssertionError(
            f"PC2 variance mismatch: {pc2_var}"
        )

    # --------------------------------------------------------
    # Seven formal module scores
    # --------------------------------------------------------

    expected_modules = {

        "Pat_ESS",
        "Pat_PSS",
        "Pat_LSS",
        "Pat_LanS",

        "Pro_EcoS",
        "Pro_EnvS",
        "Pro_SES",
    }

    actual_modules = set(
        loadings[
            "module"
        ]
    )

    if actual_modules != expected_modules:

        raise AssertionError(
            "Stage-2 loading modules mismatch.\n"
            f"Expected: {sorted(expected_modules)}\n"
            f"Found: {sorted(actual_modules)}"
        )

    # --------------------------------------------------------
    # External-reference correlations
    # --------------------------------------------------------

    cheq_r, _ = stats.pearsonr(
        cheq["EEQI"],
        cheq["CHEQ_2020"]
    )

    cheq_rho, _ = stats.spearmanr(
        cheq["EEQI"],
        cheq["CHEQ_2020"]
    )

    eqi_r, _ = stats.pearsonr(
        eqi["EEQI"],
        eqi["EQI_2020"]
    )

    eqi_rho, _ = stats.spearmanr(
        eqi["EEQI"],
        eqi["EQI_2020"]
    )

    if not np.isclose(
        cheq_r,
        0.927584520,
        atol=1e-6
    ):

        raise AssertionError(
            f"CHEQ Pearson mismatch: {cheq_r}"
        )

    if not np.isclose(
        cheq_rho,
        0.729245501,
        atol=1e-6
    ):

        raise AssertionError(
            f"CHEQ Spearman mismatch: {cheq_rho}"
        )

    if not np.isclose(
        eqi_r,
        0.874394553,
        atol=1e-6
    ):

        raise AssertionError(
            f"EQI Pearson mismatch: {eqi_r}"
        )

    if not np.isclose(
        eqi_rho,
        0.654406718,
        atol=1e-6
    ):

        raise AssertionError(
            f"EQI Spearman mismatch: {eqi_rho}"
        )

    # --------------------------------------------------------
    # QA report
    # --------------------------------------------------------

    print(
        "\nFormal Fig. 3 QA: PASS"
    )

    print(
        f"  Total subwatersheds = {len(scores)}"
    )

    print(
        f"  Main Liao = {main_liao_n}"
    )

    print(
        f"  Hun–Taizi = {hun_taizi_n}"
    )

    print(
        f"  PC1 = {pc1_var:.6f}%"
    )

    print(
        f"  PC2 = {pc2_var:.6f}%"
    )

    print(
        f"  EEQI–CHEQ Pearson r = {cheq_r:.6f}"
    )

    print(
        f"  EEQI–CHEQ Spearman rho = {cheq_rho:.6f}"
    )

    print(
        f"  EEQI–EQI Pearson r = {eqi_r:.6f}"
    )

    print(
        f"  EEQI–EQI Spearman rho = {eqi_rho:.6f}"
    )

    return (
        pc1_var,
        pc2_var
    )


# ============================================================
# 6. STANDARDIZE SYSTEM LABEL
# ============================================================

def standardize_system_label(value):

    value = str(value).strip()

    if value in [
        "Hun–Taizi River system",
        "Hun-Taizi River system",
    ]:

        return (
            "Hun–Taizi River system"
        )

    if value == "Main Liao River system":

        return (
            "Main Liao River system"
        )

    raise ValueError(
        f"Unexpected drainage_system label: {value}"
    )


# ============================================================
# 7. AXIS STYLE
# ============================================================

def style_axis(
        ax,
        full_frame=False
):

    ax.grid(
        True,

        color=PALETTE["grid"],

        linewidth=0.60,

        alpha=0.88,

        zorder=0
    )

    ax.tick_params(
        direction="out",

        color=PALETTE["axis"]
    )

    if full_frame:

        for spine in ax.spines.values():

            spine.set_visible(True)

            spine.set_color(
                PALETTE["axis"]
            )

            spine.set_linewidth(
                0.9
            )

    else:

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_color(
            PALETTE["axis"]
        )

        ax.spines["bottom"].set_color(
            PALETTE["axis"]
        )

        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)


# ============================================================
# 8. PANEL LABEL
# ============================================================

def add_panel_label(
        ax,
        label,
        x=-0.10,
        y=1.05
):

    ax.text(
        x,
        y,

        label,

        transform=ax.transAxes,

        ha="left",
        va="top",

        fontsize=14.5,

        fontweight="bold",

        color=PALETTE["text"]
    )


# ============================================================
# 9. 80% DESCRIPTIVE COVARIANCE ELLIPSE
# ============================================================

def covariance_ellipse(
        ax,
        x,
        y,
        color,
        level=0.80
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    points = np.column_stack(
        [x, y]
    )

    cov = np.cov(
        points,
        rowvar=False
    )

    eigenvalues, eigenvectors = (
        np.linalg.eigh(cov)
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = (
        eigenvalues[
            order
        ]
    )

    eigenvectors = (
        eigenvectors[
            :,
            order
        ]
    )

    radius = np.sqrt(
        chi2.ppf(
            level,
            df=2
        )
    )

    width, height = (
        2
        *
        radius
        *
        np.sqrt(
            eigenvalues
        )
    )

    angle = np.degrees(
        np.arctan2(
            eigenvectors[1, 0],
            eigenvectors[0, 0]
        )
    )

    ellipse = Ellipse(
        (
            np.mean(x),
            np.mean(y)
        ),

        width,
        height,

        angle=angle,

        facecolor=to_rgba(
            color,
            0.11
        ),

        edgecolor=to_rgba(
            color,
            0.78
        ),

        linewidth=1.25,

        linestyle=(
            0,
            (3, 2)
        ),

        zorder=1
    )

    ax.add_patch(
        ellipse
    )


# ============================================================
# 10. PANEL a — SECOND-STAGE PCA
# ============================================================

def draw_biplot(
        ax,
        scores,
        loadings,
        pc1_var,
        pc2_var
):

    scores = scores.copy()

    scores[
        "system_display"
    ] = (
        scores[
            "drainage_system"
        ]
        .apply(
            standardize_system_label
        )
    )

    plot_order = [

        "Hun–Taizi River system",
        "Main Liao River system",
    ]

    # --------------------------------------------------------
    # Points + ellipses
    # --------------------------------------------------------

    for system in plot_order:

        sub = scores.loc[
            scores[
                "system_display"
            ]
            == system
        ]

        color = (
            SYSTEM_COLORS[
                system
            ]
        )

        ax.scatter(
            sub["PC1"],
            sub["PC2"],

            s=22,

            facecolor=color,

            edgecolor="white",

            linewidth=0.30,

            alpha=0.88,

            zorder=3
        )

        covariance_ellipse(
            ax,

            sub["PC1"],
            sub["PC2"],

            color=color,

            level=0.80
        )

    # --------------------------------------------------------
    # Zero axes
    # --------------------------------------------------------

    ax.axhline(
        0,

        color=PALETTE["zero"],

        linewidth=0.85,

        zorder=2
    )

    ax.axvline(
        0,

        color=PALETTE["zero"],

        linewidth=0.85,

        zorder=2
    )

    # --------------------------------------------------------
    # Loading vectors
    # --------------------------------------------------------

    ARROW_SCALE = 0.55

    for _, row in loadings.iterrows():

        module = row["module"]

        dimension = row["dimension"]

        color = (
            DIM_COLORS[
                dimension
            ]
        )

        x2 = (
            float(
                row["PC1_loading"]
            )
            *
            ARROW_SCALE
        )

        y2 = (
            float(
                row["PC2_loading"]
            )
            *
            ARROW_SCALE
        )

        ax.annotate(
            "",

            xy=(
                x2,
                y2
            ),

            xytext=(
                0,
                0
            ),

            arrowprops=dict(

                arrowstyle="-|>",

                color=color,

                linewidth=1.70,

                mutation_scale=12.5,

                shrinkA=0,

                shrinkB=0
            ),

            zorder=5
        )

        dx, dy = (
            LABEL_OFFSETS[
                module
            ]
        )

        label_x = (
            x2
            +
            dx
        )

        label_y = (
            y2
            +
            dy
        )

        ha = (
            "left"
            if label_x >= 0
            else "right"
        )

        if module == "Pat_LanS":
            ax.plot([x2, label_x+0.01], [y2, label_y], color=color, lw=.55, zorder=5)
        ax.text(
            label_x,
            label_y,

            module,

            fontsize=10.1,
            path_effects=[patheffects.withStroke(linewidth=1.3, foreground="white", alpha=.75)],

            color=color,

            ha=ha,
            va="center",

            zorder=6
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    ax.set_xlabel(
        f"PC1 ({pc1_var:.1f}%)"
    )

    ax.set_ylabel(
        f"PC2 ({pc2_var:.1f}%)"
    )

    ax.set_title(
        "Second-stage PCA of seven module scores",

        loc="left",

        pad=7,

        fontweight="bold"
    )

    # --------------------------------------------------------
    # Limits
    # --------------------------------------------------------

    x_range = (
        scores["PC1"].max()
        -
        scores["PC1"].min()
    )

    y_range = (
        scores["PC2"].max()
        -
        scores["PC2"].min()
    )

    ax.set_xlim(
        scores["PC1"].min()
        -
        0.045
        *
        x_range,

        scores["PC1"].max()
        +
        0.045
        *
        x_range
    )

    ax.set_ylim(
        scores["PC2"].min()
        -
        0.075
        *
        y_range,

        scores["PC2"].max()
        +
        0.075
        *
        y_range
    )

    style_axis(
        ax,
        full_frame=True
    )

    # ========================================================
    # KEY FINAL CHANGE
    #
    # Explicitly control the physical axes box.
    #
    # height / width = 0.70
    #
    # This prevents the PCA panel from appearing excessively
    # wide and flattened even when the figure canvas changes.
    # ========================================================

    ax.set_box_aspect(
        0.70
    )


# ============================================================
# 11. DEDICATED LEGEND REGION
# ============================================================

def draw_pca_legends(ax):

    ax.set_xlim(
        0,
        1
    )

    ax.set_ylim(
        0,
        1
    )

    ax.axis(
        "off"
    )

    # --------------------------------------------------------
    # Module dimensions
    # --------------------------------------------------------

    dimension_order = [

        "Landscape configuration",
        "Ecological functioning",
        "Environmental quality",
        "Socioeconomic activity",
    ]

    dimension_handles = []

    for dim in dimension_order:

        dimension_handles.append(

            Line2D(
                [0, 1],
                [0, 0],

                color=DIM_COLORS[
                    dim
                ],

                linewidth=1.8,

                marker=">",

                markersize=5.5,

                markevery=[
                    1
                ]
            )
        )

    legend1 = ax.legend(

        dimension_handles,

        dimension_order,

        title="Module dimension",

        frameon=False,

        loc="upper left",

        # Move towards the PCA frame
        bbox_to_anchor=(
            -0.04,
            0.96
        ),

        borderaxespad=0,

        fontsize=9.1,

        title_fontsize=9.8,

        handlelength=2.0,

        handletextpad=0.65,

        labelspacing=0.44,

        alignment="left"
    )

    ax.add_artist(
        legend1
    )

    # --------------------------------------------------------
    # Major drainage system
    # --------------------------------------------------------

    system_handles = [

        Line2D(
            [0],
            [0],

            marker="o",

            linestyle="none",

            markerfacecolor=PALETTE[
                "hun_taizi"
            ],

            markeredgecolor="white",

            markeredgewidth=0.35,

            markersize=6.6
        ),

        Line2D(
            [0],
            [0],

            marker="o",

            linestyle="none",

            markerfacecolor=PALETTE[
                "main_liao"
            ],

            markeredgecolor="white",

            markeredgewidth=0.35,

            markersize=6.6
        ),
    ]

    ax.legend(

        system_handles,

        [
            "Hun–Taizi River system",
            "Main Liao River system",
        ],

        title="Major drainage system",

        frameon=False,

        loc="upper left",

        bbox_to_anchor=(
            -0.04,
            0.48
        ),

        borderaxespad=0,

        fontsize=9.1,

        title_fontsize=9.8,

        handletextpad=0.65,

        labelspacing=0.44,

        alignment="left"
    )


# ============================================================
# 12. REGRESSION + 95% CI
# ============================================================

def regression_ci(
        x,
        y,
        x_grid
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    slope, intercept, _, _, _ = (
        stats.linregress(
            x,
            y
        )
    )

    fitted = (
        intercept
        +
        slope
        *
        x_grid
    )

    n = len(x)

    x_mean = np.mean(x)

    sxx = np.sum(
        (
            x
            -
            x_mean
        ) ** 2
    )

    residuals = (
        y
        -
        (
            intercept
            +
            slope
            *
            x
        )
    )

    residual_se = np.sqrt(
        np.sum(
            residuals ** 2
        )
        /
        (
            n - 2
        )
    )

    t_critical = (
        stats.t.ppf(
            0.975,
            n - 2
        )
    )

    fit_se = (
        residual_se
        *
        np.sqrt(
            1 / n
            +
            (
                (
                    x_grid
                    -
                    x_mean
                ) ** 2
                /
                sxx
            )
        )
    )

    lower = (
        fitted
        -
        t_critical
        *
        fit_se
    )

    upper = (
        fitted
        +
        t_critical
        *
        fit_se
    )

    return (
        fitted,
        lower,
        upper
    )


# ============================================================
# 13. PANELS b/c
# ============================================================

def draw_external_reference(
        ax,
        df,
        y_column,
        color,
        title,
        y_label
):

    x = (
        df[
            "EEQI"
        ]
        .to_numpy(
            dtype=float
        )
    )

    y = (
        df[
            y_column
        ]
        .to_numpy(
            dtype=float
        )
    )

    # --------------------------------------------------------
    # Scatter
    # --------------------------------------------------------

    ax.scatter(
        x,
        y,

        s=20,

        facecolor=color,

        edgecolor="white",

        linewidth=0.28,

        alpha=0.83,

        zorder=3
    )

    # --------------------------------------------------------
    # Regression + 95% CI
    # --------------------------------------------------------

    x_grid = np.linspace(
        x.min(),
        x.max(),
        300
    )

    (
        fitted,
        lower,
        upper
    ) = regression_ci(
        x,
        y,
        x_grid
    )

    ax.fill_between(
        x_grid,
        lower,
        upper,

        color=color,

        alpha=0.11,

        linewidth=0,

        zorder=1
    )

    ax.plot(
        x_grid,
        fitted,

        color=color,

        linewidth=2.15,

        zorder=4
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    pearson_r, pearson_p = (
        stats.pearsonr(
            x,
            y
        )
    )

    spearman_rho, _ = (
        stats.spearmanr(
            x,
            y
        )
    )

    p_text = (
        "P < 0.001"
        if pearson_p < 0.001
        else
        f"P = {pearson_p:.3f}"
    )

    ax.text(
        0.045,
        0.955,

        (
            f"Pearson r = {pearson_r:.3f}\n"
            f"Spearman ρ = {spearman_rho:.3f}\n"
            f"{p_text}; n = {len(x)}"
        ),

        transform=ax.transAxes,

        ha="left",
        va="top",

        fontsize=9.9,

        color=PALETTE[
            "text"
        ]
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    ax.set_title(
        title,

        loc="left",

        pad=6,

        fontweight="bold"
    )

    ax.set_xlabel(
        "EEQI"
    )

    ax.set_ylabel(
        y_label
    )

    style_axis(
        ax,
        full_frame=False
    )


# ============================================================
# 14. BUILD FINAL FIGURE
# ============================================================

def build_figure(
        data,
        pc1_var,
        pc2_var
):

    # ========================================================
    # FINAL CANVAS
    #
    # Previous:
    # ~9.3 × 7.6
    #
    # New:
    # 8.6 × 7.8
    #
    # Overall figure becomes noticeably narrower/taller.
    # ========================================================

    fig = plt.figure(

        figsize=(
            8.6,
            7.8
        ),

        facecolor="white"
    )

    # ========================================================
    # 18-column grid
    #
    # TOP
    # ----
    # PCA       : 0:12
    # legend    : 12:18
    #
    # BOTTOM
    # ------
    # b         : 0:8
    # gap       : 8:10
    # c         : 10:18
    #
    # Result:
    # - wider dedicated legend region
    # - narrower PCA frame
    # - narrower validation panels
    # - clear white space between b/c
    # ========================================================

    grid = GridSpec(

        2,
        18,

        figure=fig,

        height_ratios=[
            1.18,
            1.00
        ],

        hspace=0.30,

        wspace=0.05
    )

    # --------------------------------------------------------
    # TOP
    # --------------------------------------------------------

    ax_a = fig.add_subplot(
        grid[
            0,
            0:12
        ]
    )

    ax_legend = fig.add_subplot(
        grid[
            0,
            12:18
        ]
    )

    # --------------------------------------------------------
    # BOTTOM
    # --------------------------------------------------------

    ax_b = fig.add_subplot(
        grid[
            1,
            0:8
        ]
    )

    # columns 8:10 intentionally blank

    ax_c = fig.add_subplot(
        grid[
            1,
            10:18
        ]
    )

    # ========================================================
    # Panel a
    # ========================================================

    draw_biplot(
        ax_a,

        data[
            "scores"
        ],

        data[
            "loadings"
        ],

        pc1_var,
        pc2_var
    )

    draw_pca_legends(
        ax_legend
    )

    # ========================================================
    # Panel b
    # ========================================================

    draw_external_reference(
        ax_b,

        data[
            "cheq"
        ],

        y_column="CHEQ_2020",

        color=PALETTE[
            "cheq"
        ],

        title="EEQI vs CHEQ (2020)",

        y_label="CHEQ (2020)"
    )

    # ========================================================
    # Panel c
    # ========================================================

    draw_external_reference(
        ax_c,

        data[
            "eqi"
        ],

        y_column="EQI_2020",

        color=PALETTE[
            "eqi"
        ],

        title="EEQI vs EQI (2020)",

        y_label="EQI (2020)"
    )

    # ========================================================
    # Common x limits for b/c
    # ========================================================

    all_x = np.concatenate(
        [

            data[
                "cheq"
            ][
                "EEQI"
            ].values,

            data[
                "eqi"
            ][
                "EEQI"
            ].values,
        ]
    )

    x_range = (
        all_x.max()
        -
        all_x.min()
    )

    x_padding = (
        0.035
        *
        x_range
    )

    x_min = (
        all_x.min()
        -
        x_padding
    )

    x_max = (
        all_x.max()
        +
        x_padding
    )

    ax_b.set_xlim(
        x_min,
        x_max
    )

    ax_c.set_xlim(
        x_min,
        x_max
    )

    # ========================================================
    # Individual y padding
    # ========================================================

    validation_panels = [

        (
            ax_b,
            data["cheq"],
            "CHEQ_2020"
        ),

        (
            ax_c,
            data["eqi"],
            "EQI_2020"
        ),
    ]

    for (
        ax,
        df,
        column
    ) in validation_panels:

        values = (
            df[
                column
            ]
            .to_numpy(
                dtype=float
            )
        )

        value_range = (
            values.max()
            -
            values.min()
        )

        padding = (
            0.055
            *
            value_range
        )

        ax.set_ylim(
            values.min()
            -
            padding,

            values.max()
            +
            padding
        )

    # ========================================================
    # Optional box aspect for b/c
    #
    # Slightly taller than before.
    # ========================================================

    ax_b.set_box_aspect(
        0.92
    )

    ax_c.set_box_aspect(
        0.92
    )

    # ========================================================
    # Panel labels
    # ========================================================

    add_panel_label(
        ax_a,
        "a",

        x=-0.105,
        y=1.04
    )

    add_panel_label(
        ax_b,
        "b",

        x=-0.155,
        y=1.06
    )

    add_panel_label(
        ax_c,
        "c",

        x=-0.155,
        y=1.06
    )

    # ========================================================
    # Final outer margins
    # ========================================================

    fig.subplots_adjust(

        left=0.095,

        right=0.980,

        top=0.955,

        bottom=0.080
    )

    return fig


# ============================================================
# 15. SAVE
# ============================================================

def save_figure(fig):

    png_path = (
        OUTPUT_DIR
        /
        f"{BASENAME}.png"
    )

    pdf_path = (
        OUTPUT_DIR
        /
        f"{BASENAME}.pdf"
    )

    svg_path = (
        OUTPUT_DIR
        /
        f"{BASENAME}.svg"
    )

    fig.savefig(
        png_path,

        dpi=DPI,

        bbox_inches="tight",

        facecolor="white"
    )

    fig.savefig(
        pdf_path,

        bbox_inches="tight",

        facecolor="white"
    )

    fig.savefig(
        svg_path,

        bbox_inches="tight",

        facecolor="white"
    )

    print(
        "\nSaved:"
    )

    print(
        f"PNG: {png_path}"
    )

    print(
        f"PDF: {pdf_path}"
    )

    print(
        f"SVG: {svg_path}"
    )


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print(
        "\n========================================"
    )

    print(
        "FIG. 3 FINAL NARROW LOCKED"
    )

    print(
        "NO STAGE-1"
    )

    print(
        "========================================"
    )

    data = load_data()

    (
        pc1_var,
        pc2_var
    ) = qa(
        data
    )

    print(
        "\nDrawing Fig. 3..."
    )

    fig = build_figure(
        data,
        pc1_var,
        pc2_var
    )

    print(
        "\nSaving outputs..."
    )

    save_figure(
        fig
    )

    print(
        "\nFIG3 FINAL NARROW LOCKED COMPLETE"
    )



    plt.close(
        fig
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()