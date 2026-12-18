"""Render the paper's Fig. 4b (EEQI) using the released numerical and GIS inputs.

The script uses the archived 187-subwatershed EEQI classification and Moran
statistics. The two drainage-system outlines are dissolved from the supplied
subwatershed geometries and their existing drainage-system assignments.
The land-use map and other Fig. 4 panels are not required or rendered.
The standalone map includes the relevant original shared-legend entries.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.font_manager import fontManager
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

CRS = "EPSG:32651"
SYSTEMS = {0: "Main Liao River system", 1: "Hun–Taizi River system"}
RIVERS = {
    "Daliao River": "#E31A1C",
    "Taizi River": "#FF7F0E",
    "Hun River": "#D46BE5",
    "Liao River": "#0756A6",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tables(root):
    ref = root / "figures/reference/Fig4"
    files = {
        "classes": ref / "Fig4_EEQI_class_by_HydroID.csv",
        "breaks": ref / "Fig4_EEQI_class_breaks.csv",
        "moran": ref / "Fig4_EEQI_Moran_summary.csv",
        "systems": root / "figures/contracts/Fig4_master_187.csv",
        "eeqi": root / "results/04_EEQI_FINAL/EEQI_min_max_byHydroID.csv",
        "queen": root / "data/03_AUTHORITY_CONTRACTS/queen_neighbors.csv",
        "subwatersheds": root / "figures/assets/Fig5_6_geometry/subwatersheds.gpkg",
        "rivers": root / "figures/assets/Fig5_6_geometry/major_rivers.gpkg",
    }
    # Check reference files against the release manifest without changing them.
    with (root / "MANIFEST.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["path"]: r for r in csv.DictReader(f)}
    for f in files.values():
        entry = manifest[f.relative_to(root).as_posix()]
        require(f.is_file() and f.stat().st_size == int(entry["bytes"]) and
                hashlib.sha256(f.read_bytes()).hexdigest() == entry["sha256"],
                f"Release input integrity failure: {f.name}")
    c = pd.read_csv(files["classes"]).set_index("HydroID").sort_index()
    b = pd.read_csv(files["breaks"]).set_index("class_id").sort_index()
    m = pd.read_csv(files["moran"]).iloc[0]
    y = pd.read_csv(files["eeqi"]).set_index("HydroID").sort_index()
    s = pd.read_csv(files["systems"], usecols=["HydroID", "drainage_system"]).set_index("HydroID").sort_index()
    require(len(c) == 187 and c.index.is_unique and y.index.is_unique and s.index.is_unique,
            "Expected 187 unique analytical subwatersheds")
    require(c.index.equals(y.index) and c.index.equals(s.index), "HydroID coverage differs")
    require(np.allclose(c.EEQI, y.EEQI_min_max, rtol=0, atol=1e-12), "Archived EEQI values differ")
    require(b.index.tolist() == list(range(1, 6)), "Expected five classes")
    counts = c.EEQI_class.value_counts().sort_index()
    require(counts.index.tolist() == b.index.tolist() and counts.tolist() == b.n_subwatersheds.tolist(),
            "Archived Jenks class counts differ")
    require(s.drainage_system.value_counts().to_dict() == {SYSTEMS[0]: 114, SYSTEMS[1]: 73},
            "Drainage-system assignments differ")
    # Verify the observed Global Moran's I against the archived Queen graph.
    q = pd.read_csv(files["queen"])
    edges = list(zip(q.focal_HydroID, q.neighbor_HydroID))
    require(len(edges) == len(set(edges)) == 1010 and set(edges) == {(v, u) for u, v in edges} and
            all(u in c.index and v in c.index and u != v for u, v in edges), "Invalid Queen graph")
    # The paper uses row-standardized (not binary) Queen weights.
    pos = {h: j for j, h in enumerate(c.index)}
    src, dst = np.asarray([(pos[u], pos[v]) for u, v in edges], dtype=int).T
    degree = np.bincount(src, minlength=len(c))
    require(np.all(degree > 0), "A subwatershed lacks Queen neighbors")
    weights = 1.0 / degree[src]
    z = c.EEQI.to_numpy() - c.EEQI.mean()
    denominator = float(z @ z)
    I = len(z) / weights.sum() * float(np.sum(z[src] * z[dst] * weights)) / denominator
    require(int(m.n) == 187 and abs(I - float(m.Moran_I)) < 1e-12, "Moran's I differs from archived statistic")
    rng = np.random.default_rng(int(m.seed))
    exceed = 0
    for start in range(0, int(m.permutations), 200):
        v = np.asarray([rng.permutation(z) for _ in range(min(200, int(m.permutations)-start))])
        simulated = len(z) / weights.sum() * np.sum(v[:, src] * v[:, dst] * weights, axis=1) / denominator
        exceed += int(np.count_nonzero(simulated >= I))
    mp = (1 + exceed) / (int(m.permutations) + 1)
    require(abs(mp - float(m.Moran_p)) < 1e-12, "Moran's permutation P differs from archived statistic")
    return files, c, b, m, s, I


def ogr_read(ogr, path, sql=None):
    cmd = [ogr, "-f", "GeoJSON", "/vsistdout/", str(path)]
    if sql:
        with sqlite3.connect(path) as db:
            source_wkt = db.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id="
                                    "(SELECT srs_id FROM gpkg_contents WHERE table_name='Fig4_subwatersheds_EEQ')").fetchone()[0]
        cmd += ["-dialect", "SQLite", "-sql", sql, "-s_srs", source_wkt]
    cmd += ["-t_srs", CRS, "-lco", "RFC7946=NO"]
    return json.loads(subprocess.check_output(cmd))["features"]


def load_geometry(files, systems):
    """Use GeoPandas, or GDAL's CLI if the Python GIS stack is unavailable."""
    system_id = systems.drainage_system.map({v: k for k, v in SYSTEMS.items()})
    try:
        import geopandas as gpd
    except ImportError:
        ogr = shutil.which("ogr2ogr")
        if ogr is None:
            raise ImportError("Install figures/requirements_gis.txt or make GDAL ogr2ogr available.")
        subs = ogr_read(ogr, files["subwatersheds"])
        rivers = ogr_read(ogr, files["rivers"])
        ids = ",".join(map(str, system_id.loc[system_id == 1].index.astype(int)))
        sql = (f"SELECT CASE WHEN HydroID IN ({ids}) THEN 1 ELSE 0 END AS system_id, "
               "ST_Union(Shape) AS geom FROM Fig4_subwatersheds_EEQ GROUP BY system_id")
        drains = ogr_read(ogr, files["subwatersheds"], sql)
        backend = "GDAL CLI"
    else:
        g = gpd.read_file(files["subwatersheds"])
        require(g.crs is not None and g.crs.is_projected, "Expected projected watershed geometry")
        g["system_id"] = g.HydroID.map(system_id)
        require(g.system_id.notna().all(), "Missing drainage-system assignment")
        # Dissolve in the original source CRS, then project for the map/scale.
        d = g[["system_id", "geometry"]].dissolve(by="system_id").reset_index()
        subs = json.loads(g.to_crs(CRS).to_json())["features"]
        drains = json.loads(d.to_crs(CRS).to_json())["features"]
        rivers = json.loads(gpd.read_file(files["rivers"]).to_crs(CRS).to_json())["features"]
        backend = "GeoPandas"
    require(len(subs) == 187 and len(drains) == 2, "Unexpected map geometry coverage")
    require({int(f["properties"]["system_id"]) for f in drains} == {0, 1}, "Drainage-system geometry missing")
    require(len(rivers) == 78 and {f["properties"]["display_name"] for f in rivers} == set(RIVERS),
            "River geometry coverage differs")
    return subs, drains, rivers, backend


def polygon_rings(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise ValueError(f"Unexpected polygon type: {geom['type']}")


def polygon_patch(geom):
    paths = []
    for polygon in polygon_rings(geom):
        for i, ring in enumerate(polygon):
            xy = np.asarray(ring, dtype=float)[:, :2]
            shifted = xy - xy[0]
            area = np.sum(shifted[:-1, 0]*shifted[1:, 1] - shifted[:-1, 1]*shifted[1:, 0])
            if (area > 0) != (i == 0):
                xy = xy[::-1].copy()
            codes = np.full(len(xy), MplPath.LINETO, dtype=np.uint8)
            codes[0], codes[-1] = MplPath.MOVETO, MplPath.CLOSEPOLY
            paths.append(MplPath(xy, codes))
    require(bool(paths), "Empty geometry")
    return PathPatch(MplPath.make_compound_path(*paths))


def line_parts(geom):
    if geom["type"] == "LineString":
        return [geom["coordinates"]]
    if geom["type"] == "MultiLineString":
        return geom["coordinates"]
    raise ValueError(f"Unexpected river type: {geom['type']}")


def scale_bar(ax):
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    h = ymax - ymin
    x0, y0 = xmin + .035*(xmax-xmin), ymin + .032*h
    ax.plot([x0, x0+100000], [y0, y0], color="black", lw=.9, zorder=30)
    for km in [0, 50, 100]:
        x = x0 + km*1000
        ax.plot([x, x], [y0, y0+.013*h], color="black", lw=.75, zorder=30)
        ax.text(x, y0+.018*h, f"{km}" if km != 100 else "100 km", ha="center", va="bottom",
                fontsize=6.4, zorder=30, bbox=dict(facecolor="white", edgecolor="none", pad=.35, alpha=.9))


def north_arrow(ax):
    x, y, height, width = .950, .880, .053, .045
    tip, notch = y+height, y+height*.29
    for sign, fill in [(-1, "black"), (1, "white")]:
        ax.add_patch(Polygon([(x, tip), (x+sign*width/2, y), (x, notch)], closed=True,
                             transform=ax.transAxes, facecolor=fill, edgecolor="black",
                             linewidth=.60, clip_on=False, zorder=31))
    ax.text(x, .943, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8, zorder=32)


def standalone_legend(ax, breaks):
    """Reproduce the relevant shared legend entries beneath panel b.

    Legend bounds follow the manuscript's three-decimal presentation. Actual
    class assignment continues to use the archived full-precision values.
    """
    ax.set_axis_off()
    # Three compact columns: EEQI classes, rivers, and boundary types.
    ax.text(0.0, .96, "Legend", fontsize=8.2, fontweight="bold", va="top",
            transform=ax.transAxes)
    x_eeqi, x_river, x_boundary = .0, .365, .625
    y_header = .735
    cols = [(x_eeqi, "EEQI of subwatersheds"), (x_river, "River"),
            (x_boundary, "Boundaries")]
    for xx, heading in cols:
        ax.text(xx, y_header, heading, fontsize=6.9, va="center",
                transform=ax.transAxes)
    rows = [.585, .455, .325, .195, .065]
    w, h, gap = .042, .071, .012

    def rect(x, y, fill, edge, label, linewidth=.55, fontsize=6.55):
        ax.add_patch(Rectangle((x, y-h/2), w, h, transform=ax.transAxes,
                               facecolor=fill, edgecolor=edge, lw=linewidth))
        ax.text(x+w+gap, y, label, fontsize=fontsize, ha="left",
                va="center", transform=ax.transAxes)

    labels = []
    for y, (cid, row) in zip(rows, breaks.iterrows()):
        label = (("[" if int(cid) == 1 else "(") +
                 f"{row.lower_bound:.3f}, {row.upper_bound:.3f}]")
        labels.append(label)
        rect(x_eeqi, y, row.fill_color_hex, "none", label, linewidth=0)
    for y, (name, color) in zip(rows, RIVERS.items()):
        ax.plot([x_river, x_river+w], [y, y], color=color, lw=1.3,
                solid_capstyle="round", transform=ax.transAxes)
        ax.text(x_river+w+gap, y, name, fontsize=6.55, va="center",
                transform=ax.transAxes)
    outline = breaks.outline_color_hex.unique()
    require(len(outline) == 1, "Expected a shared subwatershed outline color")
    rect(x_boundary, rows[0], "white", outline[0], "Subwatershed boundary", .75, 6.4)
    rect(x_boundary, rows[1], "none", "#D8CC54", "Hun–Taizi River system", 1.05, 6.4)
    rect(x_boundary, rows[2], "none", "#222222", "Main Liao River system", .8, 6.4)
    return labels


def draw(root, out):
    files, classes, breaks, moran, systems, moran_I = tables(root)
    subs, drains, rivers, backend = load_geometry(files, systems)
    ids = [int(f["properties"]["HydroID"]) for f in subs]
    require(len(set(ids)) == 187 and set(ids) == set(classes.index), "Map HydroIDs differ")
    polys = [polygon_patch(f["geometry"]) for f in subs]
    boxes = np.asarray([p.get_path().get_extents().extents for p in polys])
    x0, y0 = boxes[:, :2].min(axis=0)
    x1, y1 = boxes[:, 2:].max(axis=0)
    require(x1-x0 > 100000 and y1-y0 > 100000 and 0 < x0 < 1e6 and 3e6 < y0 < 6e6,
            "Map geometry not in expected metre-based UTM coordinates")
    dx, dy = .02*(x1-x0), .02*(y1-y0)
    extent = (x0-dx, x1+dx, y0-dy, y1+dy)

    # Preserve the original map panel's physical size and typography.
    # Add a separate legend beneath it, without drawing the other panels.
    font = "Times New Roman" if any(f.name == "Times New Roman" for f in fontManager.ttflist) else "Liberation Serif"
    matplotlib.rcParams.update({"font.family": [font, "DejaVu Serif"], "font.size": 8.0,
                                "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                                "figure.facecolor": "white", "savefig.facecolor": "white"})
    width = 3.10
    height = width * (extent[3]-extent[2]) / (extent[1]-extent[0])
    pad = .02
    legend_height = .95
    figure_width, figure_height = width+2*pad, height+2*pad+legend_height
    fig = plt.figure(figsize=(figure_width, figure_height), facecolor="white")
    ax = fig.add_axes([pad/figure_width, (pad+legend_height)/figure_height,
                       width/figure_width, height/figure_height])
    map_classes = classes.loc[ids, "EEQI_class"].to_numpy()
    for cid, row in breaks.iterrows():
        ax.add_collection(PatchCollection([p for p, val in zip(polys, map_classes) if val == cid],
                                         facecolor=row.fill_color_hex, edgecolor=row.outline_color_hex,
                                         linewidth=.24, zorder=2))
    for sid, color, lw in [(1, "#D8CC54", .90), (0, "#222222", .65)]:
        g = next(f["geometry"] for f in drains if int(f["properties"]["system_id"]) == sid)
        # Plot exterior system boundaries only. Interior zero-width seams in a
        # high-resolution dissolve can otherwise appear as false system lines.
        # The individual subwatershed polygons, values and outlines are unchanged.
        segments = [polygon[0] for polygon in polygon_rings(g)]
        ax.add_collection(LineCollection(segments, colors=color, linewidths=lw, zorder=6))
    for name, color in RIVERS.items():
        segments = [line for f in rivers if f["properties"]["display_name"] == name for line in line_parts(f["geometry"])]
        ax.add_collection(LineCollection(segments, colors=color, linewidths=.88, zorder=7))
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    ax.set_axis_off()
    scale_bar(ax)
    north_arrow(ax)
    ax.text(.01, .99, "(b) EEQI", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, fontweight="bold")
    p_label = "P < 0.001" if float(moran.Moran_p) < .001 else f"P = {float(moran.Moran_p):.4f}"
    ax.text(.02, .93, f"Moran's I = {moran_I:.3f}\n{p_label}", transform=ax.transAxes, ha="left", va="top", fontsize=7.2)
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor="#B6B6B6", linewidth=.42, zorder=20))
    ax_legend = fig.add_axes([(.04+pad)/figure_width, .04/figure_height,
                              (width-.08)/figure_width, .87/figure_height])
    legend_labels = standalone_legend(ax_legend, breaks)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_boxes = [t.get_window_extent(renderer) for t in ax_legend.texts]
    for box in legend_boxes:
        require(box.x0 >= 0 and box.x1 <= fig.bbox.x1 and
                box.y0 >= 0 and box.y1 <= fig.bbox.y1, "Legend text clipped")
    for i, u in enumerate(legend_boxes):
        for v in legend_boxes[i+1:]:
            require(not u.overlaps(v), "Legend text overlaps")
    out.mkdir(parents=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"Fig4b.{ext}", dpi=600, facecolor="white", edgecolor="none")
    plt.close(fig)
    qa = {"status": "PASS", "analytical_subwatersheds": 187,
          "class_counts": breaks.n_subwatersheds.astype(int).tolist(), "moran_I": float(moran_I),
          "moran_p_reference": float(moran.Moran_p), "permutations_reference": int(moran.permutations),
          "river_features": len(rivers), "drainage_systems": 2, "drainage_outline": "exterior rings of dissolved groups", "crs": CRS, "scale_bar_m": 100000,
          "legend": {"class_labels": legend_labels, "river_labels": list(RIVERS),
                     "boundary_labels": ["Subwatershed boundary", SYSTEMS[1], SYSTEMS[0]],
                     "text_layout": "PASS"},
          "font": font, "backend": backend, "land_use_or_redline_geometry_used": False,
          "input_scope": "released EEQI, subwatershed geometry, drainage labels and rivers"}
    (out / "Fig4b_QA.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Root of the extracted EEQI release (default: two directories above this script)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory outside the release")
    args = parser.parse_args()
    root, out = args.release_root.resolve(), args.out.resolve()
    require(root != out and root not in out.parents and not out.exists(), "Choose a new output directory outside the release")
    draw(root, out)


if __name__ == "__main__":
    main()
