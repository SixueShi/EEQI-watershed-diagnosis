"""H-SCALE-01: identify hydrologic-distance decay scales for upstream context.

This script is downstream of the frozen UPSTREAM-R2 analysis. It reads the
formal 187-unit data, topology-derived ancestor pairs, frozen spatial folds,
and frozen XGBoost settings. It writes only to H_scale_identification.

Chart contracts
---------------
Fig H1: seven small-multiple empirical semivariograms with exponential fits,
bootstrap bands, H, and R95. Fig H2: module H point/interval comparison.
Fig H3: H-grid predictive profiles with a declared joint-stability plateau.
Fig H4: H-grid upstream SHAP profiles. All figures use km, explicit sample
scope, restrained colors, and are inspected after export.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr


TASK = "H-SCALE-01"
SEED = 123
N_BINS = 12
N_BOOTSTRAP = 1000
N_H_GRID = 25

OUT = (Path(__file__).resolve().parents[1] / 'inputs')
UPSTREAM = (Path(__file__).resolve().parents[1] / 'inputs')
UPSTREAM_SCRIPT = Path(__file__).with_name("01_run_cumulative_upstream_analysis.py")

FORMAL_DATA = UPSTREAM / 'formal_model_matrix_raw.csv'
FOLDS = UPSTREAM / 'frozen_folds.csv'
PAIRS_FILE = UPSTREAM / "ancestor_pairs_distance.csv"
EDGES_FILE = UPSTREAM / "01_derived_187_network_edges.csv"
DISTANCE_QA_FILE = UPSTREAM / "03_hydrologic_distance_QA.csv"
AREA_QA_FILE = UPSTREAM / "04_incremental_area_QA.csv"
LINE_EXPORT = UPSTREAM / "line_remap_evidence.csv"
UPSTREAM_PERF = UPSTREAM / "09_nonheadwater_predictor_set_performance.csv"
UPSTREAM_MANIFEST = UPSTREAM / "analysis_manifest.json"

MODULES = ["Pat_ESS", "Pat_PSS", "Pat_LSS", "Pat_LanS", "Pro_EcoS", "Pro_EnvS", "Pro_SES"]
# Frozen feature order from UPSTREAM-R2. With colsample_bytree < 1, changing
# column order changes which features are sampled even when the feature set is
# mathematically identical.
MODEL_MODULES = ["Pat_ESS", "Pat_LSS", "Pat_PSS", "Pat_LanS", "Pro_SES", "Pro_EcoS", "Pro_EnvS"]

# Pre-declared identification rules. These diagnose estimability; they do not
# optimize H against EEQ prediction.
MIN_BOOT_SUCCESS = 0.80
MIN_FIT_R2 = 0.20
MIN_EMPIRICAL_RHO = 0.30
MIN_SEMIVARIANCE_RISE = 0.05
MIN_PARTIAL_SILL = 0.05
MAX_IDENTIFIABLE_CI_SUPPORT_FRACTION = 1.00
COMMON_MAX_CV = 0.50
COMMON_MIN_PAIRWISE_CI_OVERLAP = 0.70
COMMON_MIN_CANDIDATE_CI_COVERAGE = 0.70

# Pre-declared adjacent-grid stability tolerances used only to locate a
# predictive-information plateau, never to select a best-performing H.
PLATEAU_U_R2_STEP = 0.010
PLATEAU_DELTA_R2_STEP = 0.005
PLATEAU_SHAP_STEP = 0.0025
PLATEAU_SHARE_STEP = 0.025

BLUE = "#3F75B5"
GOLD = "#D9A321"
INK = "#30353B"
LIGHT_BLUE = "#BFD3EA"
GRID = "#D9DEE5"


def load_upstream_module():
    spec = importlib.util.spec_from_file_location("upstream_r2_frozen", UPSTREAM_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load frozen UPSTREAM-R2 script: {UPSTREAM_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_paths() -> None:
    required = [
        UPSTREAM_SCRIPT,
        FORMAL_DATA,
        FOLDS,
        PAIRS_FILE,
        EDGES_FILE,
        DISTANCE_QA_FILE,
        AREA_QA_FILE,
        LINE_EXPORT,
        UPSTREAM_PERF,
        UPSTREAM_MANIFEST,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing H-SCALE-01 input(s):\n" + "\n".join(missing))


def gamma_exponential(h: np.ndarray, nugget: float, partial_sill: float, a: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    return nugget + partial_sill * (1.0 - np.exp(-h / a))


def make_equal_frequency_bins(distances: pd.Series, q: int = N_BINS) -> Tuple[np.ndarray, np.ndarray]:
    labels, edges = pd.qcut(
        pd.to_numeric(distances, errors="raise"), q=q, labels=False, retbins=True, duplicates="drop"
    )
    labels = np.asarray(labels, dtype=int)
    edges = np.asarray(edges, dtype=float)
    if len(edges) - 1 < 10:
        raise ValueError("Distance quantiles collapsed below 10 empirical bins")
    return labels, edges


def summarize_bins(
    distance: np.ndarray,
    semivariance: np.ndarray,
    bin_id: np.ndarray,
    pair_weight: np.ndarray | None = None,
) -> pd.DataFrame:
    distance = np.asarray(distance, dtype=float)
    semivariance = np.asarray(semivariance, dtype=float)
    bin_id = np.asarray(bin_id, dtype=int)
    if pair_weight is None:
        pair_weight = np.ones(len(distance), dtype=float)
    else:
        pair_weight = np.asarray(pair_weight, dtype=float)
    rows = []
    for b in sorted(np.unique(bin_id)):
        mask = (bin_id == b) & np.isfinite(distance) & np.isfinite(semivariance) & (pair_weight > 0)
        if not mask.any():
            continue
        d = distance[mask]
        g = semivariance[mask]
        w = pair_weight[mask]
        n_weighted = float(np.sum(w))
        mean_g = float(np.average(g, weights=w))
        variance = float(np.average((g - mean_g) ** 2, weights=w))
        rows.append(
            {
                "bin_id": int(b),
                "distance_min_km": float(np.min(d)),
                "distance_max_km": float(np.max(d)),
                "median_distance_km": float(np.median(np.repeat(d, np.maximum(w.astype(int), 1)))),
                "mean_distance_km": float(np.average(d, weights=w)),
                "n_pairs": int(round(n_weighted)),
                "empirical_semivariance": mean_g,
                "semivariance_SE": float(math.sqrt(max(variance, 0.0) / n_weighted)),
            }
        )
    return pd.DataFrame(rows)


def fit_exponential_variogram(
    bins: pd.DataFrame,
    initial: Tuple[float, float, float] | None = None,
) -> dict:
    x = bins["mean_distance_km"].to_numpy(dtype=float)
    y = bins["empirical_semivariance"].to_numpy(dtype=float)
    n = bins["n_pairs"].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(n) & (n > 0)
    x, y, n = x[ok], y[ok], n[ok]
    if len(x) < 6 or np.ptp(x) <= 0 or np.ptp(y) <= 1e-10:
        return {"success": False, "reason": "insufficient bin variation"}

    y_max = float(max(np.max(y), 0.1))
    min_a = max(float(np.min(x[x > 0])) / 100.0, 1e-6)
    max_a = max(float(np.max(x)) * 10.0, min_a * 100.0)
    lower = np.array([0.0, 1e-8, math.log(min_a)])
    upper = np.array([max(4.0, 4.0 * y_max), max(4.0, 4.0 * y_max), math.log(max_a)])
    sqrt_w = np.sqrt(n / np.mean(n))

    def residual(theta: np.ndarray) -> np.ndarray:
        nugget, partial_sill, log_a = theta
        return sqrt_w * (gamma_exponential(x, nugget, partial_sill, math.exp(log_a)) - y)

    starts = []
    if initial is not None and all(np.isfinite(initial)) and initial[2] > 0:
        starts.append(np.array([initial[0], initial[1], math.log(initial[2])], dtype=float))
    low = float(max(0.0, np.min(y) * 0.8))
    sill0 = float(max(np.max(y) - low, 0.05))
    for fraction in (0.15, 0.35, 0.75, 1.5, 3.0):
        starts.append(np.array([low, sill0, math.log(max(np.median(x) * fraction, min_a))]))

    best = None
    for start in starts:
        start = np.minimum(np.maximum(start, lower + 1e-10), upper - 1e-10)
        try:
            result = least_squares(
                residual,
                start,
                bounds=(lower, upper),
                max_nfev=1500,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
        except (ValueError, FloatingPointError):
            continue
        if result.success and np.all(np.isfinite(result.x)):
            if best is None or result.cost < best.cost:
                best = result
    if best is None:
        return {"success": False, "reason": "nonlinear fit failed"}

    nugget, partial_sill, log_a = best.x
    a = float(math.exp(log_a))
    fitted = gamma_exponential(x, float(nugget), float(partial_sill), a)
    sse = float(np.sum(n * (y - fitted) ** 2))
    ybar = float(np.average(y, weights=n))
    sst = float(np.sum(n * (y - ybar) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else math.nan
    return {
        "success": True,
        "reason": "",
        "nugget": float(nugget),
        "partial_sill": float(partial_sill),
        "a_km": a,
        "H_km": float(a * math.log(2.0)),
        "R95_km": float(3.0 * a),
        "fit_R2": r2,
        "weighted_SSE": sse,
    }


def bootstrap_module(
    module: str,
    pair_table: pd.DataFrame,
    bin_id: np.ndarray,
    point_fit: dict,
    focal_ids: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    distances = pair_table["hydrologic_distance_km"].to_numpy(dtype=float)
    semivariance = pair_table[f"{module}_semivariance"].to_numpy(dtype=float)
    focal_to_index = {int(h): i for i, h in enumerate(focal_ids)}
    pair_focal_index = pair_table["focal_HydroID"].map(focal_to_index).to_numpy(dtype=int)
    initial = None
    if point_fit.get("success", False):
        initial = (point_fit["nugget"], point_fit["partial_sill"], point_fit["a_km"])
    rows = []
    for iteration in range(1, N_BOOTSTRAP + 1):
        sampled = rng.integers(0, len(focal_ids), size=len(focal_ids))
        cluster_counts = np.bincount(sampled, minlength=len(focal_ids)).astype(float)
        pair_weights = cluster_counts[pair_focal_index]
        bins = summarize_bins(distances, semivariance, bin_id, pair_weights)
        fit = fit_exponential_variogram(bins, initial=initial)
        rows.append(
            {
                "module": module,
                "bootstrap_iteration": iteration,
                "fit_success": bool(fit.get("success", False)),
                "nugget": fit.get("nugget", math.nan),
                "partial_sill": fit.get("partial_sill", math.nan),
                "a_km": fit.get("a_km", math.nan),
                "H_km": fit.get("H_km", math.nan),
                "R95_km": fit.get("R95_km", math.nan),
                "fit_R2": fit.get("fit_R2", math.nan),
            }
        )
    return pd.DataFrame(rows)


def piecewise_breakpoint(bins: pd.DataFrame) -> dict:
    x = bins["mean_distance_km"].to_numpy(dtype=float)
    y = bins["empirical_semivariance"].to_numpy(dtype=float)
    w = bins["n_pairs"].to_numpy(dtype=float)
    n = len(x)
    if n < 7:
        return {"breakpoint_km": math.nan, "plateau_detected": False, "reason": "too few bins"}

    def weighted_fit(design: np.ndarray) -> Tuple[np.ndarray, float]:
        root_w = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(design * root_w, y * root_w[:, 0], rcond=None)
        resid = y - design @ coef
        return coef, float(np.sum(w * resid**2))

    linear_design = np.column_stack([np.ones(n), x])
    _, linear_sse = weighted_fit(linear_design)
    best = None
    for j in range(2, n - 2):
        bp = float(x[j])
        design = np.column_stack([np.ones(n), x, np.maximum(0.0, x - bp)])
        coef, sse = weighted_fit(design)
        if best is None or sse < best["sse"]:
            best = {"breakpoint_km": bp, "coef": coef, "sse": sse}
    assert best is not None
    eps = 1e-15
    linear_aic = n * math.log(max(linear_sse / n, eps)) + 2 * 2
    piecewise_aic = n * math.log(max(best["sse"] / n, eps)) + 2 * 4
    first_slope = float(best["coef"][1])
    second_slope = float(best["coef"][1] + best["coef"][2])
    delta_aic = float(linear_aic - piecewise_aic)
    plateau = bool(
        first_slope > 0
        and abs(second_slope) <= 0.25 * abs(first_slope)
        and delta_aic >= 2.0
    )
    return {
        "breakpoint_km": best["breakpoint_km"],
        "slope_before": first_slope,
        "slope_after": second_slope,
        "slope_ratio_after_before": float(second_slope / first_slope) if first_slope != 0 else math.nan,
        "delta_AIC_vs_linear": delta_aic,
        "plateau_detected": plateau,
        "reason": "piecewise auxiliary evidence only",
    }


def overlap_fraction(intervals: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    if len(intervals) < 2:
        return math.nan, math.nan
    overlaps = []
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            lo = max(intervals[i][0], intervals[j][0])
            hi = min(intervals[i][1], intervals[j][1])
            overlaps.append(float(hi >= lo))
    return float(np.mean(overlaps)), float(np.sum(overlaps))


def pooled_metrics_from_row(perf: pd.DataFrame, model: str) -> dict:
    row = perf.loc[perf["model"].eq(model)]
    if len(row) != 1:
        raise ValueError(f"Expected one performance row for {model}, got {len(row)}")
    return row.iloc[0].to_dict()


def make_custom_upstream_values(
    data: pd.DataFrame,
    pairs: pd.DataFrame,
    weighting: str,
    reference_h_km: float | None,
) -> pd.DataFrame:
    scores = data.set_index("HydroID")[MODULES]
    rows = []
    for focal in sorted(data["HydroID"].astype(int)):
        p = pairs[pairs["focal_HydroID"].eq(focal)]
        row = {"HydroID": int(focal), "n_upstream_ancestors": int(len(p))}
        if p.empty:
            weights = np.array([], dtype=float)
        else:
            area = p["incremental_area_km2"].to_numpy(dtype=float)
            d = p["hydrologic_distance_km"].to_numpy(dtype=float)
            if weighting == "area_only":
                weights = area
            elif weighting == "exponential":
                weights = area * np.exp(-math.log(2.0) * d / float(reference_h_km))
            elif weighting == "step":
                weights = area * (d <= float(reference_h_km))
            elif weighting == "linear":
                weights = area * np.maximum(1.0 - d / (2.0 * float(reference_h_km)), 0.0)
            else:
                raise ValueError(f"Unknown weighting: {weighting}")
        positive = weights > 0
        row["n_positive_weight_ancestors"] = int(np.sum(positive))
        row["sum_raw_weights"] = float(np.sum(weights)) if len(weights) else 0.0
        if not positive.any():
            for module in MODULES:
                row[module] = math.nan
        else:
            upstream_ids = p.loc[positive, "upstream_HydroID"].astype(int).tolist()
            w = weights[positive]
            for module in MODULES:
                values = scores.loc[upstream_ids, module].to_numpy(dtype=float)
                row[module] = float(np.sum(w * values) / np.sum(w))
        rows.append(row)
    return pd.DataFrame(rows)


def merge_upstream_features(data: pd.DataFrame, upstream_values: pd.DataFrame, suffix: str) -> Tuple[pd.DataFrame, list[str]]:
    features = [f"{module}_{suffix}" for module in MODEL_MODULES]
    renamed = upstream_values[["HydroID"] + MODEL_MODULES].rename(columns=dict(zip(MODEL_MODULES, features)))
    merged = data.merge(renamed, on="HydroID", how="left", validate="one_to_one")
    return merged, features


def run_input_qa(data: pd.DataFrame, pairs: pd.DataFrame, edges: pd.DataFrame) -> Tuple[pd.DataFrame, nx.DiGraph]:
    rows = []

    def add(check: str, observed, expected, passed: bool, evidence: str = "") -> None:
        rows.append(
            {
                "check": check,
                "observed": observed,
                "expected": expected,
                "status": "PASS" if passed else "FAIL",
                "evidence": evidence,
            }
        )

    data["HydroID"] = pd.to_numeric(data["HydroID"], errors="raise").astype(int)
    pairs["focal_HydroID"] = pd.to_numeric(pairs["focal_HydroID"], errors="raise").astype(int)
    pairs["upstream_HydroID"] = pd.to_numeric(pairs["upstream_HydroID"], errors="raise").astype(int)
    edges["source_hydroid"] = pd.to_numeric(edges["source_hydroid"], errors="raise").astype(int)
    edges["target_hydroid"] = pd.to_numeric(edges["target_hydroid"], errors="raise").astype(int)

    ids = set(data["HydroID"])
    add("formal_HydroID_rows", len(data), 187, len(data) == 187)
    add("formal_HydroID_unique", data["HydroID"].nunique(), 187, data["HydroID"].nunique() == 187)
    add("ancestor_focal_pairs", len(pairs), 1895, len(pairs) == 1895)
    duplicate_pairs = int(pairs.duplicated(["focal_HydroID", "upstream_HydroID"]).sum())
    add("ancestor_focal_pair_duplicates", duplicate_pairs, 0, duplicate_pairs == 0)

    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(ids))
    graph.add_edges_from(edges[["source_hydroid", "target_hydroid"]].itertuples(index=False, name=None))
    add("graph_nodes", graph.number_of_nodes(), 187, graph.number_of_nodes() == 187)
    add("graph_edges", graph.number_of_edges(), 182, graph.number_of_edges() == 182)
    add("graph_DAG", int(nx.is_directed_acyclic_graph(graph)), 1, nx.is_directed_acyclic_graph(graph))

    observed_pairs = set(zip(pairs["focal_HydroID"], pairs["upstream_HydroID"]))
    expected_pairs = {
        (int(focal), int(upstream))
        for focal in graph.nodes
        for upstream in nx.ancestors(graph, focal)
    }
    add(
        "all_pairs_exactly_flow_connected_ancestors",
        int(observed_pairs == expected_pairs),
        1,
        observed_pairs == expected_pairs,
        f"observed={len(observed_pairs)}; expected={len(expected_pairs)}",
    )

    distance = pd.to_numeric(pairs["hydrologic_distance_km"], errors="coerce")
    area = pd.to_numeric(pairs["incremental_area_km2"], errors="coerce")
    add("hydrologic_distance_finite", int(np.isfinite(distance).all()), 1, np.isfinite(distance).all())
    add("hydrologic_distance_positive", int((distance > 0).all()), 1, bool((distance > 0).all()))
    add("incremental_area_finite", int(np.isfinite(area).all()), 1, np.isfinite(area).all())
    add("incremental_area_positive", int((area > 0).all()), 1, bool((area > 0).all()))

    distance_qa = pd.read_csv(DISTANCE_QA_FILE)
    distance_unit_rows = distance_qa[distance_qa["check"].eq("distance_units")]
    units_ok = len(distance_unit_rows) == 1 and str(distance_unit_rows.iloc[0]["observed"]).lower() == "km" and str(distance_unit_rows.iloc[0]["status"]).upper() == "PASS"
    add("hydrologic_distance_units", "km" if units_ok else "not verified", "km", units_ok)

    missing_cells = int(data[MODULES].isna().sum().sum()) if set(MODULES).issubset(data.columns) else -1
    add("seven_module_columns_present", int(set(MODULES).issubset(data.columns)), 1, set(MODULES).issubset(data.columns))
    add("seven_module_unexpected_missing_cells", missing_cells, 0, missing_cells == 0)

    line_export = pd.read_csv(LINE_EXPORT)
    remap_results = []
    for old_id, final_id in ((74, 75), (184, 177)):
        row = line_export[pd.to_numeric(line_export["DrainID"], errors="coerce").eq(old_id)]
        passed = bool(
            len(row) == 1
            and int(row.iloc[0]["FinalDrainID"]) == final_id
            and int(row.iloc[0]["Internal187"]) == 1
        )
        remap_results.append(passed)
        add(f"remap_{old_id}_to_{final_id}_inherited", int(passed), 1, passed)

    prior_distance_pass = bool((distance_qa["status"].astype(str).str.upper() == "PASS").all())
    area_qa = pd.read_csv(AREA_QA_FILE)
    prior_area_pass = bool((area_qa["status"].astype(str).str.upper() == "PASS").all())
    add("UPSTREAM_R2_distance_QA_inherited", int(prior_distance_pass), 1, prior_distance_pass)
    add("UPSTREAM_R2_area_QA_inherited", int(prior_area_pass), 1, prior_area_pass)

    manifest = json.loads(UPSTREAM_MANIFEST.read_text(encoding="utf-8"))
    manifest_ok = bool(
        manifest.get("final_graph_nodes") == 187
        and manifest.get("ancestor_focal_pairs") == 1895
        and manifest.get("scientific_model_changed") is False
    )
    add("UPSTREAM_R2_manifest_contract", int(manifest_ok), 1, manifest_ok)
    return pd.DataFrame(rows), graph


def classify_module_estimate(
    point_fit: dict,
    bootstrap_summary: dict,
    empirical_rho: float,
    empirical_rise: float,
    support_p05: float,
    support_p95: float,
) -> Tuple[str, str]:
    if not point_fit.get("success", False):
        return "NO_CLEAR_DISTANCE_DECAY", "exponential fit did not converge"
    if (
        point_fit["partial_sill"] < MIN_PARTIAL_SILL
        or (empirical_rho <= 0 and empirical_rise <= 0)
        or point_fit["fit_R2"] < 0.10
    ):
        return "NO_CLEAR_DISTANCE_DECAY", "empirical/fitted semivariance does not support a clear increase"

    support_span = support_p95 - support_p05
    h = point_fit["H_km"]
    ci_width = bootstrap_summary["H_CI97_5_km"] - bootstrap_summary["H_CI2_5_km"]
    criteria = {
        "H_inside_P05_P95_support": support_p05 <= h <= support_p95,
        "bootstrap_success": bootstrap_summary["bootstrap_success_rate"] >= MIN_BOOT_SUCCESS,
        "CI_not_network_scale_wide": np.isfinite(ci_width)
        and ci_width <= MAX_IDENTIFIABLE_CI_SUPPORT_FRACTION * support_span,
        "fit_R2": point_fit["fit_R2"] >= MIN_FIT_R2,
        "empirical_rho": empirical_rho >= MIN_EMPIRICAL_RHO,
        "empirical_rise": empirical_rise >= MIN_SEMIVARIANCE_RISE,
    }
    if all(criteria.values()):
        return "H_IDENTIFIABLE", "; ".join(f"{k}=PASS" for k in criteria)
    failed = [key for key, value in criteria.items() if not value]
    return "H_WEAKLY_IDENTIFIED", "failed: " + ", ".join(failed)


def build_common_summary(estimates: pd.DataFrame, boot_ci: pd.DataFrame) -> pd.DataFrame:
    identified = estimates[estimates["identification_status"].eq("H_IDENTIFIABLE")].copy()
    n_identified = len(identified)
    if n_identified:
        values = identified["diagnostic_fit_H_km"].to_numpy(dtype=float)
        mean_h = float(np.mean(values))
        median_h = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        cv = float(np.std(values, ddof=1) / mean_h) if n_identified > 1 and mean_h != 0 else 0.0
        ranges = (float(np.min(values)), float(np.max(values)))
        ci_index = boot_ci.set_index("module")
        intervals = [
            (float(ci_index.loc[module, "H_CI2_5_km"]), float(ci_index.loc[module, "H_CI97_5_km"]))
            for module in identified["module"]
        ]
        overlap_rate, overlap_pairs = overlap_fraction(intervals)
        candidate_coverage = float(np.mean([lo <= median_h <= hi for lo, hi in intervals]))
    else:
        mean_h = median_h = q25 = q75 = cv = math.nan
        ranges = (math.nan, math.nan)
        overlap_rate = overlap_pairs = candidate_coverage = math.nan

    common_supported = bool(
        n_identified >= 4
        and cv <= COMMON_MAX_CV
        and overlap_rate >= COMMON_MIN_PAIRWISE_CI_OVERLAP
        and candidate_coverage >= COMMON_MIN_CANDIDATE_CI_COVERAGE
    )
    if common_supported:
        scenario = "COMMON_H_SUPPORTED"
    elif n_identified >= 4:
        scenario = "MODULE_SPECIFIC_H_SUPPORTED"
    else:
        scenario = "DISTANCE_DECAY_NOT_ROBUSTLY_IDENTIFIED"
    return pd.DataFrame(
        [
            {
                "identifiable_modules": n_identified,
                "total_modules": len(MODULES),
                "mean_identifiable_H_km": mean_h,
                "median_common_H_candidate_km": median_h,
                "H_Q25_km": float(q25),
                "H_Q75_km": float(q75),
                "H_IQR_km": float(q75 - q25) if np.isfinite(q25) and np.isfinite(q75) else math.nan,
                "H_CV": cv,
                "H_min_km": ranges[0],
                "H_max_km": ranges[1],
                "pairwise_bootstrap_CI_overlap_rate": overlap_rate,
                "pairwise_bootstrap_CI_overlap_pairs": overlap_pairs,
                "common_candidate_CI_coverage": candidate_coverage,
                "common_H_supported": common_supported,
                "scenario": scenario,
                "candidate_rule": "median of H_IDENTIFIABLE module point estimates; never selected by EEQ performance",
            }
        ]
    )


def evaluate_h_grid(
    upstream_r2,
    data: pd.DataFrame,
    pairs: pd.DataFrame,
    folds: pd.DataFrame,
    h_candidates: pd.DataFrame,
    nonhead_ids: set[int],
    baseline: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    params, frozen_rounds, final_rounds, _ = upstream_r2.model_contract()
    fold_map = folds.set_index("HydroID")["fold_id"]
    predictive_rows = []
    shap_rows = []
    for index, candidate in enumerate(h_candidates.itertuples(index=False), start=1):
        h = float(candidate.H_km)
        values = upstream_r2.make_upstream_values(data, pairs, h)
        model_data, upstream_features = merge_upstream_features(data, values, "Hgrid")
        model_data["fold_id"] = model_data["HydroID"].map(fold_map).astype(int)
        subset = model_data[model_data["HydroID"].isin(nonhead_ids)].copy().sort_values("HydroID")
        configs = [
            ("H_predictive_profile", "U", upstream_features),
            ("H_predictive_profile", "LU", upstream_r2.LOCAL + upstream_features),
            ("H_predictive_profile", "LNU", upstream_r2.LOCAL + upstream_r2.NEIGHBOR + upstream_features),
        ]
        perf, _ = upstream_r2.fit_model_grid(
            subset, subset["fold_id"], configs, frozen_rounds, params
        )
        p = perf.set_index("model")
        predictive_rows.append(
            {
                "H_km": h,
                "candidate_role": candidate.candidate_role,
                "U_only_R2": float(p.loc["U", "spatial_oof_R2"]),
                "LU_R2": float(p.loc["LU", "spatial_oof_R2"]),
                "L_R2": baseline["L_R2"],
                "N_R2": baseline["N_R2"],
                "LN_R2": baseline["LN_R2"],
                "LNU_R2": float(p.loc["LNU", "spatial_oof_R2"]),
                "delta_LU_minus_L_R2": float(p.loc["LU", "spatial_oof_R2"] - baseline["L_R2"]),
                "delta_LNU_minus_LN_R2": float(p.loc["LNU", "spatial_oof_R2"] - baseline["LN_R2"]),
                "U_RMSE": float(p.loc["U", "RMSE"]),
                "LU_RMSE": float(p.loc["LU", "RMSE"]),
                "LNU_RMSE": float(p.loc["LNU", "RMSE"]),
                "predictive_origin_hierarchy": "Local>Neighborhood>Upstream"
                if baseline["L_R2"] > baseline["N_R2"] > float(p.loc["U", "spatial_oof_R2"])
                else "CHANGED",
                "folds_reused": True,
                "parameters_reoptimized": False,
            }
        )
        _, shap_summary = upstream_r2.fit_full_shap(
            model_data,
            upstream_r2.LOCAL + upstream_r2.NEIGHBOR + upstream_features,
            upstream_features,
            f"H={h:.9f} km",
            final_rounds,
            params,
            nonhead_ids,
        )
        shap_summary["H_km"] = h
        shap_summary["candidate_role"] = candidate.candidate_role
        shap_rows.append(shap_summary)
        if index % 5 == 0 or index == len(h_candidates):
            print(f"H-grid progress: {index}/{len(h_candidates)}", flush=True)
    return pd.DataFrame(predictive_rows).sort_values("H_km"), pd.DataFrame(shap_rows).sort_values("H_km")


def detect_joint_predictive_plateau(
    predictive: pd.DataFrame,
    shap_profile: pd.DataFrame,
) -> Tuple[pd.DataFrame, dict]:
    merged = predictive.merge(
        shap_profile[["H_km", "median_nonheadwater_upstream_abs_shap", "median_nonheadwater_upstream_share_cross_boundary"]],
        on="H_km",
        how="inner",
        validate="one_to_one",
    ).sort_values("H_km").reset_index(drop=True)
    stable = []
    for i in range(len(merged)):
        lo = max(0, i - 1)
        hi = min(len(merged), i + 2)
        window = merged.iloc[lo:hi]
        checks = [
            np.ptp(window["U_only_R2"]) <= 2 * PLATEAU_U_R2_STEP,
            np.ptp(window["delta_LU_minus_L_R2"]) <= 2 * PLATEAU_DELTA_R2_STEP,
            np.ptp(window["delta_LNU_minus_LN_R2"]) <= 2 * PLATEAU_DELTA_R2_STEP,
            np.ptp(window["median_nonheadwater_upstream_abs_shap"]) <= 2 * PLATEAU_SHAP_STEP,
            np.ptp(window["median_nonheadwater_upstream_share_cross_boundary"]) <= 2 * PLATEAU_SHARE_STEP,
        ]
        stable.append(bool(all(checks)))
    merged["joint_predictive_plateau"] = stable

    best_start = best_end = None
    start = None
    for i, value in enumerate(stable + [False]):
        if value and start is None:
            start = i
        if not value and start is not None:
            end = i - 1
            if best_start is None or (end - start) > (best_end - best_start):
                best_start, best_end = start, end
            start = None
    detected = best_start is not None and (best_end - best_start + 1) >= 3
    summary = {
        "plateau_detected": bool(detected),
        "plateau_H_min_km": float(merged.loc[best_start, "H_km"]) if detected else math.nan,
        "plateau_H_max_km": float(merged.loc[best_end, "H_km"]) if detected else math.nan,
        "plateau_candidate_count": int(best_end - best_start + 1) if detected else 0,
        "definition": "largest >=3-candidate run with locally stable U R2, delta R2, upstream SHAP, and upstream CB share",
    }
    return merged, summary


def evaluate_weight_functions(
    upstream_r2,
    data: pd.DataFrame,
    pairs: pd.DataFrame,
    folds: pd.DataFrame,
    nonhead_ids: set[int],
    baseline: dict,
    reference_h_km: float,
) -> pd.DataFrame:
    params, frozen_rounds, final_rounds, _ = upstream_r2.model_contract()
    fold_map = folds.set_index("HydroID")["fold_id"]
    definitions = [
        ("area_only", None, "w=A"),
        ("exponential", reference_h_km, "w=A*exp[-ln(2)d/Href]"),
        ("step", reference_h_km, "w=A for d<=Href; else 0"),
        ("linear", reference_h_km, "w=A*max(1-d/(2Href),0); half-weight at Href"),
    ]
    rows = []
    for weighting, h, definition in definitions:
        values = make_custom_upstream_values(data, pairs, weighting, h)
        model_data, upstream_features = merge_upstream_features(data, values, "Wfun")
        model_data["fold_id"] = model_data["HydroID"].map(fold_map).astype(int)
        subset = model_data[model_data["HydroID"].isin(nonhead_ids)].copy().sort_values("HydroID")
        configs = [
            ("weight_function_sensitivity", "U", upstream_features),
            ("weight_function_sensitivity", "LU", upstream_r2.LOCAL + upstream_features),
            ("weight_function_sensitivity", "LNU", upstream_r2.LOCAL + upstream_r2.NEIGHBOR + upstream_features),
        ]
        perf, _ = upstream_r2.fit_model_grid(subset, subset["fold_id"], configs, frozen_rounds, params)
        p = perf.set_index("model")
        _, shap_summary = upstream_r2.fit_full_shap(
            model_data,
            upstream_r2.LOCAL + upstream_r2.NEIGHBOR + upstream_features,
            upstream_features,
            weighting,
            final_rounds,
            params,
            nonhead_ids,
        )
        nonmissing = int(subset[upstream_features].notna().all(axis=1).sum())
        rows.append(
            {
                "weighting_function": weighting,
                "weight_definition": definition,
                "reference_H_km": h,
                "nonheadwaters_with_nonmissing_upstream": nonmissing,
                "U_only_R2": float(p.loc["U", "spatial_oof_R2"]),
                "LU_R2": float(p.loc["LU", "spatial_oof_R2"]),
                "LNU_R2": float(p.loc["LNU", "spatial_oof_R2"]),
                "delta_LU_minus_L_R2": float(p.loc["LU", "spatial_oof_R2"] - baseline["L_R2"]),
                "delta_LNU_minus_LN_R2": float(p.loc["LNU", "spatial_oof_R2"] - baseline["LN_R2"]),
                "median_nonheadwater_upstream_abs_shap": shap_summary["median_nonheadwater_upstream_abs_shap"],
                "median_nonheadwater_upstream_share_cross_boundary": shap_summary["median_nonheadwater_upstream_share_cross_boundary"],
                "predictive_origin_hierarchy": "Local>Neighborhood>Upstream"
                if baseline["L_R2"] > baseline["N_R2"] > float(p.loc["U", "spatial_oof_R2"])
                else "CHANGED",
                "global_SHAP_origin_hierarchy": shap_summary["global_origin_hierarchy"],
                "nonheadwater_SHAP_origin_hierarchy": shap_summary["nonheadwater_origin_hierarchy"],
                "folds_reused": True,
                "parameters_reoptimized": False,
            }
        )
    return pd.DataFrame(rows)


def style_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_fig_h1(
    variogram: pd.DataFrame,
    estimates: pd.DataFrame,
    bootstrap_draws: pd.DataFrame,
    max_distance: float,
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(14, 17), sharex=True, sharey=True)
    axes = axes.ravel()
    x_grid = np.linspace(0, max_distance, 240)
    estimate_index = estimates.set_index("module")
    for ax, module in zip(axes, MODULES):
        v = variogram[variogram["module"].eq(module)].sort_values("mean_distance_km")
        e = estimate_index.loc[module]
        ax.errorbar(
            v["mean_distance_km"],
            v["empirical_semivariance"],
            yerr=1.96 * v["semivariance_SE"],
            fmt="o",
            color=INK,
            ecolor="#8D98A5",
            capsize=2,
            markersize=4,
            label="Empirical ±1.96 SE",
        )
        if np.isfinite(e["diagnostic_fit_H_km"]):
            fit_y = gamma_exponential(x_grid, e["nugget"], e["partial_sill"], e["a_km"])
            ax.plot(x_grid, fit_y, color=BLUE, linewidth=2, label="Exponential fit")
            draws = bootstrap_draws[
                bootstrap_draws["module"].eq(module) & bootstrap_draws["fit_success"]
            ]
            if len(draws):
                draw_curves = np.vstack(
                    [
                        gamma_exponential(x_grid, row.nugget, row.partial_sill, row.a_km)
                        for row in draws.itertuples(index=False)
                        if np.isfinite(row.nugget) and np.isfinite(row.partial_sill) and np.isfinite(row.a_km)
                    ]
                )
                lo, hi = np.quantile(draw_curves, [0.025, 0.975], axis=0)
                ax.fill_between(x_grid, lo, hi, color=LIGHT_BLUE, alpha=0.45, linewidth=0, label="Bootstrap 95% band")
            annotations = []
            if e["diagnostic_fit_H_km"] <= max_distance:
                ax.axvline(e["diagnostic_fit_H_km"], color=GOLD, linestyle="--", linewidth=1.6, label="H")
            else:
                annotations.append(f"H={e['diagnostic_fit_H_km']:.0f} km > support")
            if e["R95_km"] <= max_distance:
                ax.axvline(e["R95_km"], color="#8D98A5", linestyle=":", linewidth=1.5, label="R95")
            else:
                annotations.append(f"R95={e['R95_km']:.0f} km > support")
            if annotations:
                ax.text(
                    0.98,
                    0.95,
                    "\n".join(annotations),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.5,
                    color="#5D6670",
                )
        ax.set_title(f"{module} — {e['identification_status']}", fontsize=11, color=INK)
        ax.set_ylabel("Semivariance of z-score")
        ax.set_xlim(0, max_distance * 1.03)
        style_axis(ax)
    axes[-1].axis("off")
    for ax in axes[-2:]:
        if ax.get_visible():
            ax.set_xlabel("Hydrologic distance (km)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.012))
    fig.suptitle("Flow-connected empirical semivariograms and exponential decay fits", fontsize=18, color=INK, y=0.995)
    fig.text(0.5, 0.977, "Twelve equal-frequency bins; 1,895 ancestor–focal pairs; clustered bootstrap by 90 focal units", ha="center", color="#5D6670")
    fig.tight_layout(rect=[0, 0.04, 1, 0.965])
    fig.savefig(OUT / "Fig_H1_module_decay_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_h2(
    estimates: pd.DataFrame,
    boot_ci: pd.DataFrame,
    common_candidate: float,
    support_p10: float,
    support_p90: float,
) -> None:
    merged = estimates.merge(
        boot_ci[["module", "H_CI2_5_km", "H_CI97_5_km"]], on="module", validate="one_to_one"
    ).copy()
    order = MODULES[::-1]
    merged["module"] = pd.Categorical(merged["module"], categories=order, ordered=True)
    merged = merged.sort_values("module")
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    colors = {
        "H_IDENTIFIABLE": BLUE,
        "H_WEAKLY_IDENTIFIED": GOLD,
        "NO_CLEAR_DISTANCE_DECAY": "#9AA6B2",
    }
    for y, row in enumerate(merged.itertuples(index=False)):
        h = float(row.diagnostic_fit_H_km)
        lo = float(row.H_CI2_5_km)
        hi = float(row.H_CI97_5_km)
        if np.isfinite(h) and np.isfinite(lo) and np.isfinite(hi):
            color = colors[row.identification_status]
            ax.errorbar(
                h,
                y,
                xerr=[[h - lo], [hi - h]],
                fmt="o" if row.identification_status == "H_IDENTIFIABLE" else "o",
                markerfacecolor=color if row.identification_status == "H_IDENTIFIABLE" else "white",
                markeredgecolor=color,
                color=color,
                capsize=4,
                linewidth=1.8,
                markersize=7,
            )
    ax.axvspan(support_p10, support_p90, color=LIGHT_BLUE, alpha=0.28, label="Network-distance P10–P90")
    if np.isfinite(common_candidate):
        ax.axvline(common_candidate, color=INK, linestyle="--", linewidth=1.5, label=f"Median candidate = {common_candidate:.1f} km")
    ax.legend(frameon=False, loc="upper right")
    ax.set_yticks(range(len(merged)), merged["module"].astype(str))
    ax.set_xscale("log")
    ax.set_xlabel("Exponential covariance half-decay distance H (km)")
    fig.suptitle("Module-specific hydrologic-distance scale estimates", fontsize=16, color=INK, y=0.98)
    fig.text(0.5, 0.94, "Points are diagnostic fits; intervals are focal-cluster bootstrap 95% CIs", ha="center", color="#5D6670")
    style_axis(ax)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT / "Fig_H2_module_H_CI.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_h3(predictive: pd.DataFrame, plateau: dict, common_candidate: float) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    specifications = [
        ("U_only_R2", "U-only spatial OOF R²", BLUE),
        ("delta_LU_minus_L_R2", "ΔR² (LU − L)", GOLD),
        ("delta_LNU_minus_LN_R2", "ΔR² (LNU − LN)", INK),
    ]
    for ax, (column, ylabel, color) in zip(axes, specifications):
        ax.plot(predictive["H_km"], predictive[column], marker="o", markersize=3.5, color=color, linewidth=1.7)
        if column != "U_only_R2":
            ax.axhline(0, color="#8D98A5", linewidth=1, linestyle=":")
        if plateau["plateau_detected"]:
            ax.axvspan(plateau["plateau_H_min_km"], plateau["plateau_H_max_km"], color=LIGHT_BLUE, alpha=0.35)
        if np.isfinite(common_candidate):
            ax.axvline(common_candidate, color=INK, linewidth=1.3, linestyle="--")
        ax.set_ylabel(ylabel)
        style_axis(ax)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel("Hydrologic half-decay distance H (km; log scale)")
    fig.suptitle("Predictive-information profiles across H (fixed model settings)", fontsize=17, color=INK, y=0.985)
    fig.text(0.5, 0.95, "P10–P90 network-supported H grid; shaded region is the joint local-stability plateau", ha="center", color="#5D6670")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "Fig_H3_H_performance_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_h4(shap_profile: pd.DataFrame, plateau: dict, common_candidate: float) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    specifications = [
        ("median_nonheadwater_upstream_abs_shap", "Median Upstream |SHAP|\n(non-headwaters)", BLUE),
        ("median_nonheadwater_upstream_share_cross_boundary", "Median Upstream share of CB\n(non-headwaters)", GOLD),
    ]
    for ax, (column, ylabel, color) in zip(axes, specifications):
        ax.plot(shap_profile["H_km"], shap_profile[column], marker="o", markersize=3.5, color=color, linewidth=1.7)
        if plateau["plateau_detected"]:
            ax.axvspan(plateau["plateau_H_min_km"], plateau["plateau_H_max_km"], color=LIGHT_BLUE, alpha=0.35)
        if np.isfinite(common_candidate):
            ax.axvline(common_candidate, color=INK, linewidth=1.3, linestyle="--")
        ax.set_ylabel(ylabel)
        style_axis(ax)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel("Hydrologic half-decay distance H (km; log scale)")
    fig.suptitle("Upstream SHAP profiles across hydrologic-distance scales", fontsize=17, color=INK, y=0.985)
    fig.text(0.5, 0.945, "Full-187 sensitivity refits; headwater upstream SHAP is computational only and is not ecologically interpreted", ha="center", color="#5D6670")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT / "Fig_H4_H_SHAP_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    require_paths()
    upstream_r2 = load_upstream_module()
    data = pd.read_csv(FORMAL_DATA)
    pairs = pd.read_csv(PAIRS_FILE)
    edges = pd.read_csv(EDGES_FILE)
    folds = pd.read_csv(FOLDS)

    qa, graph = run_input_qa(data, pairs, edges)
    qa.to_csv(OUT / "01_H_input_QA.csv", index=False)
    if qa["status"].eq("FAIL").any():
        failure = "# H_SCALE_INPUT_QA_FAILED\n\nAt least one Gate 1 input check failed. No H estimation or model sensitivity was run.\n"
        (OUT / "11_H_SCALE_INTERPRETATION.md").write_text(failure, encoding="utf-8")
        (OUT / "12_H_SCALE_HANDOFF.md").write_text(failure, encoding="utf-8")
        raise SystemExit("H_SCALE_INPUT_QA_FAILED")

    folds["HydroID"] = pd.to_numeric(folds["HydroID"], errors="raise").astype(int)
    fold_ok = bool(
        set(folds["HydroID"]) == set(data["HydroID"])
        and folds["block_size_m"].eq(30000).all()
        and folds["kfold"].eq(5).all()
        and folds["seed"].eq(123).all()
        and folds["block_iterations"].eq(200).all()
    )
    if not fold_ok:
        raise ValueError("Frozen 30-km fold contract failed")

    pair_table = pairs.copy()
    bin_id, bin_edges = make_equal_frequency_bins(pair_table["hydrologic_distance_km"], N_BINS)
    pair_table["distance_bin_id"] = bin_id
    support = pair_table["hydrologic_distance_km"].quantile([0.05, 0.10, 0.90, 0.95])
    support_p05, support_p10, support_p90, support_p95 = map(float, support.values)
    focal_ids = np.array(sorted(pair_table["focal_HydroID"].unique()), dtype=int)
    if len(focal_ids) != 90:
        raise ValueError("Cluster-bootstrap focal count is not 90")

    z_lookup = data.set_index("HydroID")[MODULES].copy()
    z_lookup = (z_lookup - z_lookup.mean(axis=0)) / z_lookup.std(axis=0, ddof=0)
    variogram_frames = []
    estimate_rows = []
    bootstrap_frames = []
    bootstrap_ci_rows = []
    breakpoint_rows = []
    seed_sequences = np.random.SeedSequence(SEED).spawn(len(MODULES))

    for module_index, module in enumerate(MODULES):
        upstream_z = pair_table["upstream_HydroID"].map(z_lookup[module]).to_numpy(dtype=float)
        focal_z = pair_table["focal_HydroID"].map(z_lookup[module]).to_numpy(dtype=float)
        pair_table[f"{module}_semivariance"] = 0.5 * (upstream_z - focal_z) ** 2
        bins = summarize_bins(
            pair_table["hydrologic_distance_km"].to_numpy(dtype=float),
            pair_table[f"{module}_semivariance"].to_numpy(dtype=float),
            bin_id,
        )
        point_fit = fit_exponential_variogram(bins)
        module_rng = np.random.default_rng(seed_sequences[module_index])
        boot = bootstrap_module(module, pair_table, bin_id, point_fit, focal_ids, module_rng)
        bootstrap_frames.append(boot)
        successful = boot[boot["fit_success"] & np.isfinite(boot["H_km"])].copy()
        success_rate = float(len(successful) / N_BOOTSTRAP)
        if len(successful):
            ci025, median_h, ci975 = np.quantile(successful["H_km"], [0.025, 0.5, 0.975])
        else:
            ci025 = median_h = ci975 = math.nan
        bootstrap_summary = {
            "bootstrap_success_rate": success_rate,
            "bootstrap_H_median_km": float(median_h),
            "H_CI2_5_km": float(ci025),
            "H_CI97_5_km": float(ci975),
        }
        rho = float(spearmanr(bins["mean_distance_km"], bins["empirical_semivariance"]).statistic)
        empirical_rise = float(
            bins.tail(3)["empirical_semivariance"].mean()
            - bins.head(3)["empirical_semivariance"].mean()
        )
        status, status_reason = classify_module_estimate(
            point_fit, bootstrap_summary, rho, empirical_rise, support_p05, support_p95
        )
        estimate_row = {
            "module": module,
            "method": "flow-connected empirical variogram; exponential weighted nonlinear least squares",
            "n_subwatersheds_zscored": 187,
            "n_ancestor_focal_pairs": len(pair_table),
            "n_distance_bins": len(bins),
            "nugget": point_fit.get("nugget", math.nan),
            "partial_sill": point_fit.get("partial_sill", math.nan),
            "a_km": point_fit.get("a_km", math.nan),
            "diagnostic_fit_H_km": point_fit.get("H_km", math.nan),
            "identified_H_km": point_fit.get("H_km", math.nan) if status == "H_IDENTIFIABLE" else math.nan,
            "R95_km": point_fit.get("R95_km", math.nan),
            "fit_R2": point_fit.get("fit_R2", math.nan),
            "empirical_distance_semivariance_Spearman_rho": rho,
            "last3_minus_first3_semivariance": empirical_rise,
            "monotonic_decay_supported": bool(rho > 0 and empirical_rise > 0),
            "identification_status": status,
            "identification_reason": status_reason,
            "distance_support_P05_km": support_p05,
            "distance_support_P95_km": support_p95,
        }
        estimate_rows.append(estimate_row)
        bootstrap_ci_rows.append(
            {
                "module": module,
                "point_estimate_H_km": point_fit.get("H_km", math.nan),
                **bootstrap_summary,
                "successful_fits": len(successful),
                "requested_bootstrap_replicates": N_BOOTSTRAP,
                "cluster_unit": "focal non-headwater HydroID",
                "n_clusters": len(focal_ids),
                "seed": SEED,
                "identification_status": status,
            }
        )
        breakpoint = piecewise_breakpoint(bins)
        breakpoint_rows.append(
            {
                "module": module,
                **breakpoint,
                "fitted_H_km": point_fit.get("H_km", math.nan),
                "breakpoint_minus_H_km": breakpoint["breakpoint_km"] - point_fit.get("H_km", math.nan),
                "identification_status": status,
            }
        )

        bins = bins.copy()
        bins["module"] = module
        bins["zscore_ddof"] = 0
        bins["fit_nugget"] = point_fit.get("nugget", math.nan)
        bins["fit_partial_sill"] = point_fit.get("partial_sill", math.nan)
        bins["fit_a_km"] = point_fit.get("a_km", math.nan)
        bins["fit_H_km"] = point_fit.get("H_km", math.nan)
        bins["fit_R95_km"] = point_fit.get("R95_km", math.nan)
        if point_fit.get("success", False):
            bins["fitted_semivariance"] = gamma_exponential(
                bins["mean_distance_km"].to_numpy(dtype=float),
                point_fit["nugget"],
                point_fit["partial_sill"],
                point_fit["a_km"],
            )
        else:
            bins["fitted_semivariance"] = math.nan
        if len(successful):
            curves = np.vstack(
                [
                    gamma_exponential(
                        bins["mean_distance_km"].to_numpy(dtype=float),
                        row.nugget,
                        row.partial_sill,
                        row.a_km,
                    )
                    for row in successful.itertuples(index=False)
                ]
            )
            bins["fitted_semivariance_CI2_5"] = np.quantile(curves, 0.025, axis=0)
            bins["fitted_semivariance_CI97_5"] = np.quantile(curves, 0.975, axis=0)
        else:
            bins["fitted_semivariance_CI2_5"] = math.nan
            bins["fitted_semivariance_CI97_5"] = math.nan
        bins["identification_status"] = status
        variogram_frames.append(bins)
        print(f"Variogram/bootstrap complete: {module} ({module_index + 1}/{len(MODULES)})", flush=True)

    variogram = pd.concat(variogram_frames, ignore_index=True)
    estimates = pd.DataFrame(estimate_rows)
    bootstrap_draws = pd.concat(bootstrap_frames, ignore_index=True)
    bootstrap_ci = pd.DataFrame(bootstrap_ci_rows)
    breakpoints = pd.DataFrame(breakpoint_rows)
    variogram.to_csv(OUT / "02_flow_connected_empirical_variogram.csv", index=False)
    estimates.to_csv(OUT / "03_module_H_estimates.csv", index=False)
    bootstrap_ci.to_csv(OUT / "04_module_H_bootstrap_CI.csv", index=False)
    bootstrap_draws.to_csv(OUT / "04b_module_H_bootstrap_draws.csv.gz", index=False, compression="gzip")

    common = build_common_summary(estimates, bootstrap_ci)
    common_candidate = float(common.iloc[0]["median_common_H_candidate_km"])
    diagnostic_reference_h = (
        common_candidate
        if np.isfinite(common_candidate)
        else float(pair_table["hydrologic_distance_km"].median())
    )
    reference_h_source = (
        "median of H_IDENTIFIABLE modules"
        if np.isfinite(common_candidate)
        else "network-distance P50 sensitivity reference because no H was identifiable; not a formal H recommendation"
    )

    h_grid = np.geomspace(support_p10, support_p90, N_H_GRID)
    candidate_rows = [{"H_km": float(h), "candidate_role": "P10-P90 log-spaced sensitivity grid"} for h in h_grid]
    if np.isfinite(common_candidate) and support_p10 <= common_candidate <= support_p90 and not np.isclose(h_grid, common_candidate, rtol=1e-8).any():
        candidate_rows.append({"H_km": common_candidate, "candidate_role": "independently estimated median H candidate"})
    candidates = pd.DataFrame(candidate_rows).drop_duplicates("H_km").sort_values("H_km").reset_index(drop=True)
    candidates["distance_support_P10_km"] = support_p10
    candidates["distance_support_P90_km"] = support_p90
    candidates["grid_selection_rule"] = "approximately log-spaced from all-pair hydrologic-distance P10 to P90; not performance-tuned"

    prior_perf = pd.read_csv(UPSTREAM_PERF)
    prior_primary = prior_perf[prior_perf["phase"].eq("predictor_set_comparison")].set_index("model")
    baseline = {
        "L_R2": float(prior_primary.loc["L", "spatial_oof_R2"]),
        "N_R2": float(prior_primary.loc["N", "spatial_oof_R2"]),
        "LN_R2": float(prior_primary.loc["LN", "spatial_oof_R2"]),
    }
    nonhead_ids = set(pair_table["focal_HydroID"].astype(int).unique())
    predictive, shap_profile = evaluate_h_grid(
        upstream_r2, data, pairs, folds, candidates, nonhead_ids, baseline
    )
    plateau_merged, plateau = detect_joint_predictive_plateau(predictive, shap_profile)
    plateau_flags = plateau_merged[["H_km", "joint_predictive_plateau"]]
    predictive = predictive.merge(plateau_flags, on="H_km", how="left", validate="one_to_one")
    shap_profile = shap_profile.merge(plateau_flags, on="H_km", how="left", validate="one_to_one")
    candidates = candidates.merge(plateau_flags, on="H_km", how="left", validate="one_to_one")
    candidates.to_csv(OUT / "07_H_candidate_grid.csv", index=False)
    predictive.to_csv(OUT / "08_H_predictive_profile.csv", index=False)
    shap_profile.to_csv(OUT / "09_H_SHAP_profile.csv", index=False)

    independent_h_in_plateau = bool(
        np.isfinite(common_candidate)
        and plateau["plateau_detected"]
        and plateau["plateau_H_min_km"] <= common_candidate <= plateau["plateau_H_max_km"]
    )
    reasonable_h_changes_hierarchy = bool(
        predictive["predictive_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
        or shap_profile["global_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
        or shap_profile["nonheadwater_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
    )

    weight_reference = common_candidate if np.isfinite(common_candidate) else diagnostic_reference_h
    weight_sensitivity = evaluate_weight_functions(
        upstream_r2,
        data,
        pairs,
        folds,
        nonhead_ids,
        baseline,
        weight_reference,
    )
    weight_sensitivity["reference_H_source"] = reference_h_source
    weight_sensitivity.to_csv(OUT / "10_weight_function_sensitivity.csv", index=False)
    weighting_changes_hierarchy = bool(
        weight_sensitivity["predictive_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
        or weight_sensitivity["global_SHAP_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
        or weight_sensitivity["nonheadwater_SHAP_origin_hierarchy"].ne("Local>Neighborhood>Upstream").any()
    )

    common_supported = bool(common.iloc[0]["common_H_supported"])
    n_identified = int(common.iloc[0]["identifiable_modules"])
    if reasonable_h_changes_hierarchy or weighting_changes_hierarchy:
        final_status = "D: H_CHOICE_MATERIALLY_CHANGES_DIAGNOSIS"
    elif common_supported and independent_h_in_plateau:
        final_status = "A: COMMON_H_ROBUSTLY_SUPPORTED"
    elif n_identified >= 4 and not common_supported:
        final_status = "B: MODULE_SPECIFIC_H_REQUIRED"
    else:
        final_status = "C: DISTANCE_DECAY_WEAK_OR_UNIDENTIFIABLE"

    plateau_breaks = breakpoints[breakpoints["plateau_detected"] & np.isfinite(breakpoints["breakpoint_km"])]
    breakpoint_min = float(plateau_breaks["breakpoint_km"].min()) if len(plateau_breaks) else math.nan
    breakpoint_max = float(plateau_breaks["breakpoint_km"].max()) if len(plateau_breaks) else math.nan
    breakpoints["plateau_breakpoint_range_min_km"] = breakpoint_min
    breakpoints["plateau_breakpoint_range_max_km"] = breakpoint_max
    breakpoints.to_csv(OUT / "06_breakpoint_plateau_summary.csv", index=False)

    common["distance_support_P10_km"] = support_p10
    common["distance_support_P90_km"] = support_p90
    common["diagnostic_reference_H_km"] = diagnostic_reference_h
    common["diagnostic_reference_H_source"] = reference_h_source
    common["predictive_plateau_detected"] = plateau["plateau_detected"]
    common["predictive_plateau_H_min_km"] = plateau["plateau_H_min_km"]
    common["predictive_plateau_H_max_km"] = plateau["plateau_H_max_km"]
    common["independent_H_in_predictive_plateau"] = independent_h_in_plateau
    common["reasonable_H_changes_hierarchy"] = reasonable_h_changes_hierarchy
    common["weight_function_changes_hierarchy"] = weighting_changes_hierarchy
    common["final_status"] = final_status
    common.to_csv(OUT / "05_common_H_summary.csv", index=False)

    make_fig_h1(variogram, estimates, bootstrap_draws, float(pair_table["hydrologic_distance_km"].max()))
    make_fig_h2(estimates, bootstrap_ci, common_candidate, support_p10, support_p90)
    make_fig_h3(predictive, plateau, common_candidate)
    make_fig_h4(shap_profile, plateau, common_candidate)

    estimate_md = estimates.merge(
        bootstrap_ci[["module", "H_CI2_5_km", "H_CI97_5_km"]], on="module", validate="one_to_one"
    )
    module_lines = []
    for row in estimate_md.itertuples(index=False):
        if row.identification_status == "H_IDENTIFIABLE":
            h_text = f"{row.diagnostic_fit_H_km:.3f}"
        elif row.identification_status == "H_WEAKLY_IDENTIFIED":
            h_text = f"not formally identifiable (diagnostic fit {row.diagnostic_fit_H_km:.3f})"
        else:
            h_text = "not identifiable"
        ci_text = f"[{row.H_CI2_5_km:.3f}, {row.H_CI97_5_km:.3f}]" if np.isfinite(row.H_CI2_5_km) else "NA"
        module_lines.append(f"| {row.module} | {h_text} | {ci_text} | {row.identification_status} |")
    module_table = "\n".join(module_lines)
    if len(plateau_breaks) >= 2:
        breakpoint_text = f"{breakpoint_min:.3f}–{breakpoint_max:.3f} km across {len(plateau_breaks)} modules"
    elif len(plateau_breaks) == 1:
        breakpoint_text = f"no robust cross-module range; one auxiliary plateau at {breakpoint_min:.3f} km ({plateau_breaks.iloc[0]['module']})"
    else:
        breakpoint_text = "no robust auxiliary plateau breakpoint"
    common_text = f"{common_candidate:.3f} km" if np.isfinite(common_candidate) else "not available"

    interpretation = f"""# H-SCALE-01 interpretation

## Safeguards and method

- Inputs were inherited from the passed UPSTREAM-R2 187-node DAG; topology and formal scientific products were read-only.
- No offline SSN/SSN2 installation was available, so the declared flow-connected empirical-variogram fallback was used.
- Seven formal modules were z-scored across 187 units only for diagnosis. Semivariance used all 1,895 flow-connected ancestor–focal pairs in 12 equal-frequency distance bins.
- Exponential variograms used `gamma(h)=nugget+partial_sill*[1-exp(-h/a)]`; `H=a*ln(2)` and `R95=3a` are reported separately.
- Uncertainty used {N_BOOTSTRAP} focal-cluster bootstrap replicates (90 non-headwater focal clusters; seed {SEED}). Pairwise-independent bootstrap was not used.
- The H grid was defined from distance P10={support_p10:.3f} km to P90={support_p90:.3f} km. Frozen folds, parameters, and boosting rounds were reused without retuning.

## Module estimates

| Module | H (km) | Cluster-bootstrap 95% CI (km) | Identification |
|---|---:|---:|---|
{module_table}

## Common-scale and auxiliary evidence

- Identifiable modules: {n_identified}/7.
- Median/common H candidate: {common_text}. Common H supported: {'YES' if common_supported else 'NO'}.
- Auxiliary breakpoint/plateau range: {breakpoint_text}. Breakpoints are not treated as H truth.
- Predictive-information plateau: {plateau['plateau_H_min_km']:.3f}–{plateau['plateau_H_max_km']:.3f} km if detected; detected={'YES' if plateau['plateau_detected'] else 'NO'}.
- Independently estimated H lies in predictive plateau: {'YES' if independent_h_in_plateau else 'NO'}.
- Reasonable H variation changes Local > Neighborhood > Upstream: {'YES' if reasonable_h_changes_hierarchy else 'NO'}.
- Weighting-function sensitivity changes the hierarchy: {'YES' if weighting_changes_hierarchy else 'NO'}.

## Final status

`{final_status}`

These are spatial-dependence diagnostics, not pollutant half-lives or causal propagation estimates. No formal upstream variable, XGBoost model, SHAP package, constraint class, manuscript, or Fig. 6–9 was changed.

`scientific model changed = NO`
"""
    (OUT / "11_H_SCALE_INTERPRETATION.md").write_text(interpretation, encoding="utf-8")

    handoff = f"""# H-SCALE-01 handoff

Final status: `{final_status}`

Identifiable module H values: {n_identified}/7. Median/common candidate: {common_text}. Common H supported: {'YES' if common_supported else 'NO'}.
Predictive hierarchy changed across P10–P90 H: {'YES' if reasonable_h_changes_hierarchy else 'NO'}. Weight-function hierarchy changed: {'YES' if weighting_changes_hierarchy else 'NO'}.

Required outputs 01–12, four figures, bootstrap draws, and the reproducible script are stored in `{OUT}`.

`scientific model changed = NO`
"""
    (OUT / "12_H_SCALE_HANDOFF.md").write_text(handoff, encoding="utf-8")

    manifest = {
        "task": TASK,
        "status": final_status,
        "source_modified": False,
        "scientific_model_changed": False,
        "method": "flow-connected empirical variogram fallback",
        "graph_nodes": graph.number_of_nodes(),
        "ancestor_focal_pairs": len(pair_table),
        "nonheadwater_clusters": len(focal_ids),
        "bootstrap_replicates": N_BOOTSTRAP,
        "seed": SEED,
        "identifiable_modules": n_identified,
        "common_H_candidate_km": common_candidate if np.isfinite(common_candidate) else None,
        "common_H_supported": common_supported,
        "breakpoint_plateau_range_km": [breakpoint_min, breakpoint_max] if np.isfinite(breakpoint_min) else None,
        "breakpoint_plateau_module_count": int(len(plateau_breaks)),
        "predictive_plateau_km": [plateau["plateau_H_min_km"], plateau["plateau_H_max_km"]] if plateau["plateau_detected"] else None,
        "independent_H_in_predictive_plateau": independent_h_in_plateau,
        "reasonable_H_changes_hierarchy": reasonable_h_changes_hierarchy,
        "weight_function_changes_hierarchy": weighting_changes_hierarchy,
        "inputs": {
            "formal_data": str(FORMAL_DATA),
            "pairs": str(PAIRS_FILE),
            "edges": str(EDGES_FILE),
            "folds": str(FOLDS),
            "frozen_upstream_script": str(UPSTREAM_SCRIPT),
        },
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result = {
        "status": final_status,
        "identifiable_modules": n_identified,
        "common_H_candidate_km": common_candidate if np.isfinite(common_candidate) else None,
        "common_H_supported": common_supported,
        "breakpoint_plateau_range_km": [breakpoint_min, breakpoint_max] if np.isfinite(breakpoint_min) else None,
        "predictive_plateau_km": [plateau["plateau_H_min_km"], plateau["plateau_H_max_km"]] if plateau["plateau_detected"] else None,
        "independent_H_in_predictive_plateau": independent_h_in_plateau,
        "reasonable_H_changes_hierarchy": reasonable_h_changes_hierarchy,
        "weight_function_changes_hierarchy": weighting_changes_hierarchy,
        "output": str(OUT),
    }
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit("Use run_R13B.py; historical GIS source-stage entry is not included.")
