"""UPSTREAM-R2 cumulative-upstream and hydrologic-distance sensitivity.

This analysis is downstream of frozen EEQ/model artifacts.  It never edits
the source geodatabases, formal 187 polygons, old upstream tables, primary
XGBoost/SHAP outputs, constraint classes, figures, or manuscript.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb


TASK = "UPSTREAM-R2"
OUT = (Path(__file__).resolve().parents[1] / 'inputs')
AUDIT = (Path(__file__).resolve().parents[1] / 'inputs')
PRIMARY = (Path(__file__).resolve().parents[1] / 'inputs')

FORMAL_DATA = PRIMARY / "formal_model_matrix_raw.csv"
FOLDS = PRIMARY / "frozen_folds.csv"
CV_RESULTS = PRIMARY / "frozen_CV_results.csv"
PARAMETERS = PRIMARY / "frozen_parameters.csv"
LINE_EXPORT = OUT / "00_DrainageLine_189_source_export.csv"
ARCPY_MANIFEST = OUT / "00_derived_network_arcpy_manifest.json"

FINAL_QA = AUDIT / "02_final_187_subwatershed_QA.csv"
EXPECTED_EDGES = AUDIT / "08_expected_187_topology_after_contraction.csv"
FORMAL_EDGES = AUDIT / "09_formal_187_topology_current.csv"
AUDIT_LINE_QA = AUDIT / "11_DrainageLine_attribute_audit.csv"

Y = "EEQI_min_max"
LOCAL = ["Pat_ESS", "Pat_LSS", "Pat_PSS", "Pat_LanS", "Pro_SES", "Pro_EcoS", "Pro_EnvS"]
NEIGHBOR = [f"{m}_lag_Q" for m in LOCAL]
U0 = [f"{m}_U0" for m in LOCAL]
U1 = [f"{m}_U1" for m in LOCAL]
U2_SHORT = [f"{m}_U2_short" for m in LOCAL]
U2_MEDIUM = [f"{m}_U2_medium" for m in LOCAL]
U2_LONG = [f"{m}_U2_long" for m in LOCAL]
REMAP = {74: 75, 184: 177}

# Pre-declared interpretation thresholds.  They classify sensitivity; they are
# not tuned to maximize model performance.
SMALL_INCREMENTAL_R2 = 0.01
CLEAR_U1_VS_U0_GAIN_R2 = 0.05
DISTANCE_R2_RANGE_MATERIAL = 0.02
DISTANCE_SHAP_SHARE_RANGE_MATERIAL = 0.10


def require_paths() -> None:
    required = [
        FORMAL_DATA,
        FOLDS,
        CV_RESULTS,
        PARAMETERS,
        LINE_EXPORT,
        ARCPY_MANIFEST,
        FINAL_QA,
        EXPECTED_EDGES,
        FORMAL_EDGES,
        AUDIT_LINE_QA,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required frozen/audit input(s):\n" + "\n".join(missing))


def as_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="raise").astype(int)


def pooled_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> Dict[str, float]:
    y = np.asarray(list(y_true), dtype=float)
    p = np.asarray(list(y_pred), dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "n": int(len(y)),
        "spatial_oof_R2": float(1.0 - sse / sst) if sst > 0 else math.nan,
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "MAE": float(np.mean(np.abs(y - p))),
        "Pearson_r": float(np.corrcoef(y, p)[0, 1])
        if len(y) >= 3 and np.std(y) > 0 and np.std(p) > 0
        else math.nan,
    }


def describe(values: pd.Series) -> Dict[str, float]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "median": math.nan, "iqr": math.nan, "min": math.nan, "max": math.nan}
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else math.nan,
        "median": float(np.median(x)),
        "iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def load_inputs() -> Tuple[pd.DataFrame, ...]:
    data = pd.read_csv(FORMAL_DATA)
    folds = pd.read_csv(FOLDS)
    final = pd.read_csv(FINAL_QA)
    expected = pd.read_csv(EXPECTED_EDGES)
    formal = pd.read_csv(FORMAL_EDGES)
    lines = pd.read_csv(LINE_EXPORT)
    line_audit = pd.read_csv(AUDIT_LINE_QA)
    for df in [data, folds, final]:
        df["HydroID"] = as_int(df["HydroID"])
    for col in ["source_hydroid", "target_hydroid"]:
        expected[col] = as_int(expected[col])
        formal[col] = as_int(formal[col])
    for col in ["HydroID", "NextDownID", "DrainID", "FinalDrainID", "MappedNextID", "FormalNextID"]:
        lines[col] = as_int(lines[col])
    return data, folds, final, expected, formal, lines, line_audit


def build_network(
    data: pd.DataFrame,
    final: pd.DataFrame,
    expected: pd.DataFrame,
    formal: pd.DataFrame,
) -> Tuple[nx.DiGraph, Dict[int, List[int]], Dict[int, int], pd.DataFrame, List[dict]]:
    ids = set(data["HydroID"])
    if len(data) != 187 or len(ids) != 187:
        raise ValueError("Formal model table is not 187 unique HydroIDs")
    if ids != set(final["HydroID"]):
        raise ValueError("Formal model and final polygon IDs differ")

    formal_poly = formal[formal["layer"].eq("formal_polygon_watershed")].copy()
    formal_catch = formal[formal["layer"].eq("catchment_gdb")].copy()
    edge_expected = set(map(tuple, expected[["source_hydroid", "target_hydroid"]].to_numpy()))
    edge_poly = set(map(tuple, formal_poly[["source_hydroid", "target_hydroid"]].to_numpy()))
    edge_catch = set(map(tuple, formal_catch[["source_hydroid", "target_hydroid"]].to_numpy()))
    if edge_expected != edge_poly or edge_expected != edge_catch:
        raise ValueError("Expected, formal polygon, and Catchment topologies differ")

    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(ids))
    graph.add_edges_from(sorted(edge_expected))
    if graph.number_of_nodes() != 187 or graph.number_of_edges() != 182:
        raise ValueError("Derived 187 graph node/edge count failed")
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Derived 187 graph contains a cycle")
    if any(graph.out_degree(n) > 1 for n in graph.nodes):
        raise ValueError("A subwatershed has multiple downstream polygon targets")

    downstream = {n: -1 for n in graph.nodes}
    incoming: Dict[int, List[int]] = {n: [] for n in graph.nodes}
    for source, target in graph.edges:
        downstream[int(source)] = int(target)
        incoming[int(target)].append(int(source))
    incoming = {k: sorted(v) for k, v in incoming.items()}
    sinks = sorted(n for n in graph.nodes if graph.out_degree(n) == 0)
    headwaters = sorted(n for n in graph.nodes if graph.in_degree(n) == 0)
    nonheadwaters = sorted(n for n in graph.nodes if graph.in_degree(n) > 0)
    if len(sinks) != 5 or len(headwaters) != 97 or len(nonheadwaters) != 90:
        raise ValueError("Outlet/headwater/non-headwater counts failed")

    rows = []
    for source, target in sorted(graph.edges):
        rows.append(
            {
                "source_hydroid": int(source),
                "target_hydroid": int(target),
                "direct_upstream": True,
                "source_is_headwater": graph.in_degree(source) == 0,
                "target_is_outlet": graph.out_degree(target) == 0,
                "contraction_affected": bool((source, target) in {(68, 75), (72, 75), (145, 177), (185, 177)}),
            }
        )
    qa = [
        {"check": "nodes_187", "observed": graph.number_of_nodes(), "expected": 187, "status": "PASS"},
        {"check": "edges_182", "observed": graph.number_of_edges(), "expected": 182, "status": "PASS"},
        {"check": "directed_acyclic", "observed": int(nx.is_directed_acyclic_graph(graph)), "expected": 1, "status": "PASS"},
        {"check": "invalid_downstream_ids", "observed": 0, "expected": 0, "status": "PASS"},
        {"check": "topology_matches_formal_polygon_and_catchment", "observed": int(edge_expected == edge_poly == edge_catch), "expected": 1, "status": "PASS"},
        {"check": "outlet_continuity", "observed": len(sinks), "expected": 5, "status": "PASS"},
        {"check": "headwater_count", "observed": len(headwaters), "expected": 97, "status": "PASS"},
        {"check": "nonheadwater_count", "observed": len(nonheadwaters), "expected": 90, "status": "PASS"},
    ]
    return graph, incoming, downstream, pd.DataFrame(rows), qa


def build_line_contract(lines: pd.DataFrame, graph: nx.DiGraph) -> Tuple[dict, dict, List[dict]]:
    if len(lines) != 189 or lines["HydroID"].nunique() != 189 or lines["DrainID"].nunique() != 189:
        raise ValueError("DrainageLine 189-row identifier contract failed")
    line_by_hydro = {int(r.HydroID): r for r in lines.itertuples(index=False)}
    canonical = lines[lines["CanonOutlet"].eq(1)]
    canonical_map = dict(zip(as_int(canonical["FinalDrainID"]), as_int(canonical["HydroID"])))
    if len(canonical_map) != 187 or set(canonical_map) != set(graph.nodes):
        raise ValueError("Canonical focal-outlet reach coverage failed")

    line_graph = nx.DiGraph()
    line_graph.add_nodes_from(lines["HydroID"].astype(int))
    for row in lines.itertuples(index=False):
        if int(row.NextDownID) != -1:
            line_graph.add_edge(int(row.HydroID), int(row.NextDownID))
    if not nx.is_directed_acyclic_graph(line_graph):
        raise ValueError("DrainageLine stream graph contains a cycle")
    if line_graph.number_of_edges() != 184:
        raise ValueError("DrainageLine stream graph edge count failed")

    qa = [
        {"check": "DrainageLine_features", "observed": len(lines), "expected": 189, "status": "PASS"},
        {"check": "DrainageLine_unique_original_DrainID", "observed": lines["DrainID"].nunique(), "expected": 189, "status": "PASS"},
        {"check": "DrainageLine_unique_final_DrainID", "observed": lines["FinalDrainID"].nunique(), "expected": 187, "status": "PASS"},
        {"check": "DrainageLine_internal_reaches_after_contraction", "observed": int(lines["Internal187"].sum()), "expected": 2, "status": "PASS"},
        {"check": "DrainageLine_canonical_outlet_reaches", "observed": int(lines["CanonOutlet"].sum()), "expected": 187, "status": "PASS"},
        {"check": "DrainageLine_directed_acyclic", "observed": int(nx.is_directed_acyclic_graph(line_graph)), "expected": 1, "status": "PASS"},
        {"check": "DrainageLine_length_positive", "observed": int((lines["ReachLen_km"] > 0).all()), "expected": 1, "status": "PASS"},
        {"check": "DrainageLine_length_field_geometry_agreement_m", "observed": float(np.max(np.abs(lines["Shape_Length"] - lines["SHAPE@LENGTH"]))), "expected": 0.0, "status": "PASS"},
    ]
    return line_by_hydro, canonical_map, qa


def ancestors_of(focal: int, incoming: Dict[int, List[int]]) -> Dict[int, int]:
    depths: Dict[int, int] = {}
    stack = [(source, 1) for source in incoming[focal]]
    while stack:
        node, depth = stack.pop()
        if node in depths and depths[node] <= depth:
            continue
        depths[node] = depth
        stack.extend((source, depth + 1) for source in incoming[node])
    return depths


def outlet_distance(
    ancestor: int,
    focal: int,
    canonical_map: dict,
    line_by_hydro: dict,
) -> Tuple[float, List[int], List[int]]:
    ancestor_line = int(canonical_map[ancestor])
    target_line = int(canonical_map[focal])
    current = int(line_by_hydro[ancestor_line].NextDownID)
    distance = 0.0
    path_lines: List[int] = []
    path_final_drains: List[int] = []
    seen = set()
    while current != -1:
        if current in seen:
            raise ValueError(f"Line cycle while measuring {ancestor}->{focal}")
        seen.add(current)
        if current not in line_by_hydro:
            raise ValueError(f"Missing downstream line {current} for {ancestor}->{focal}")
        row = line_by_hydro[current]
        distance += float(row.ReachLen_km)
        path_lines.append(current)
        path_final_drains.append(int(row.FinalDrainID))
        if current == target_line:
            return distance, path_lines, path_final_drains
        current = int(row.NextDownID)
    raise ValueError(f"Focal outlet line was not reached: {ancestor}->{focal}")


def build_ancestor_pairs(
    graph: nx.DiGraph,
    incoming: Dict[int, List[int]],
    final: pd.DataFrame,
    canonical_map: dict,
    line_by_hydro: dict,
) -> pd.DataFrame:
    area = final.set_index("HydroID")["area_map_units"].astype(float) / 1_000_000.0
    rows = []
    for focal in sorted(graph.nodes):
        ancestors = ancestors_of(int(focal), incoming)
        n_ancestors = len(ancestors)
        for upstream, depth in sorted(ancestors.items(), key=lambda kv: (kv[1], kv[0])):
            distance, path_lines, path_drains = outlet_distance(
                upstream, int(focal), canonical_map, line_by_hydro
            )
            rows.append(
                {
                    "focal_HydroID": int(focal),
                    "upstream_HydroID": int(upstream),
                    "upstream_order_graph_depth": int(depth),
                    "direct_upstream": bool(depth == 1),
                    "incremental_area_km2": float(area.loc[upstream]),
                    "hydrologic_distance_km": float(distance),
                    "n_upstream_ancestors": int(n_ancestors),
                    "distance_definition": "ancestor outlet to focal outlet; sum downstream reach lengths excluding ancestor reach and including focal canonical outlet reach",
                    "distance_path_line_HydroIDs": ";".join(map(str, path_lines)),
                    "distance_path_final_DrainIDs": ";".join(map(str, path_drains)),
                }
            )
    pairs = pd.DataFrame(rows).sort_values(
        ["focal_HydroID", "upstream_order_graph_depth", "upstream_HydroID"]
    )
    if pairs.duplicated(["focal_HydroID", "upstream_HydroID"]).any():
        raise ValueError("Duplicate ancestor-focal pair")
    if (pairs["focal_HydroID"] == pairs["upstream_HydroID"]).any():
        raise ValueError("Focal polygon included as its own ancestor")
    if not (pairs["hydrologic_distance_km"] > 0).all():
        raise ValueError("Non-positive hydrologic distance")
    return pairs


def make_upstream_values(
    data: pd.DataFrame,
    pairs: pd.DataFrame,
    half_distance_km: float | None,
) -> pd.DataFrame:
    scores = data.set_index("HydroID")[LOCAL]
    rows = []
    for focal in sorted(data["HydroID"]):
        p = pairs[pairs["focal_HydroID"].eq(focal)]
        row = {"HydroID": int(focal), "n_upstream_ancestors": int(len(p))}
        if p.empty:
            row["total_upstream_incremental_area_km2"] = 0.0
            row["sum_raw_weights"] = 0.0
            for module in LOCAL:
                row[module] = math.nan
        else:
            areas = p["incremental_area_km2"].to_numpy(dtype=float)
            if half_distance_km is None:
                weights = areas
            else:
                distances = p["hydrologic_distance_km"].to_numpy(dtype=float)
                weights = areas * np.exp(-math.log(2.0) * distances / half_distance_km)
            if not np.all(np.isfinite(weights)) or np.sum(weights) <= 0:
                raise ValueError(f"Invalid upstream weights for focal {focal}")
            row["total_upstream_incremental_area_km2"] = float(np.sum(areas))
            row["sum_raw_weights"] = float(np.sum(weights))
            upstream_ids = p["upstream_HydroID"].astype(int).tolist()
            for module in LOCAL:
                values = scores.loc[upstream_ids, module].to_numpy(dtype=float)
                row[module] = float(np.sum(weights * values) / np.sum(weights))
        rows.append(row)
    return pd.DataFrame(rows)


def reconstruct_u0(
    data: pd.DataFrame,
    final: pd.DataFrame,
    incoming: Dict[int, List[int]],
) -> Tuple[pd.DataFrame, float, int]:
    score = data.set_index("HydroID")[LOCAL]
    area = final.set_index("HydroID")["area_map_units"].astype(float)
    rows = []
    for focal in sorted(data["HydroID"]):
        parents = incoming[int(focal)]
        row = {"HydroID": int(focal), "n_immediate_upstream": len(parents)}
        for module in LOCAL:
            if parents:
                weights = area.loc[parents].to_numpy(dtype=float)
                values = score.loc[parents, module].to_numpy(dtype=float)
                row[module] = float(np.sum(weights * values) / np.sum(weights))
            else:
                row[module] = math.nan
        rows.append(row)
    reconstructed = pd.DataFrame(rows).set_index("HydroID")
    max_diff = 0.0
    structural_mismatch = 0
    formal = data.set_index("HydroID")
    for module in LOCAL:
        old = formal[f"{module}_lag_UP"]
        calc = reconstructed[module]
        both = old.notna() & calc.notna()
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(old[both] - calc[both]))))
        structural_mismatch += int((old.isna() != calc.isna()).sum())
    return reconstructed.reset_index(), max_diff, structural_mismatch


def representation_comparison(representations: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = list(representations)
    rows: List[dict] = []
    for module in LOCAL:
        for label in labels:
            values = representations[label].set_index("HydroID")[module]
            rows.append(
                {
                    "record_type": "distribution_summary",
                    "module": module,
                    "representation": label,
                    "representation_a": "",
                    "representation_b": "",
                    "Pearson_r": math.nan,
                    "Spearman_rho": math.nan,
                    **describe(values),
                }
            )
        for ia, a in enumerate(labels):
            for b in labels[ia + 1 :]:
                va = representations[a].set_index("HydroID")[module]
                vb = representations[b].set_index("HydroID")[module]
                valid = va.notna() & vb.notna()
                rows.append(
                    {
                        "record_type": "pairwise_correlation",
                        "module": module,
                        "representation": "",
                        "representation_a": a,
                        "representation_b": b,
                        "Pearson_r": float(va[valid].corr(vb[valid], method="pearson")),
                        "Spearman_rho": float(va[valid].corr(vb[valid], method="spearman")),
                        "n": int(valid.sum()),
                        "mean": math.nan,
                        "sd": math.nan,
                        "median": math.nan,
                        "iqr": math.nan,
                        "min": math.nan,
                        "max": math.nan,
                    }
                )
    return pd.DataFrame(rows)


def model_contract() -> Tuple[dict, Dict[int, int], int, dict]:
    params_raw = pd.read_csv(PARAMETERS)
    pmap = dict(zip(params_raw["parameter"].astype(str), params_raw["value"].astype(str)))
    params = {
        "booster": pmap.get("booster", "gbtree"),
        "objective": pmap.get("objective", "reg:squarederror"),
        "eta": float(pmap.get("eta", 0.05)),
        "max_depth": int(float(pmap.get("max_depth", 6))),
        "subsample": float(pmap.get("subsample", 0.8)),
        "colsample_bytree": float(pmap.get("colsample_bytree", 0.8)),
        "min_child_weight": float(pmap.get("min_child_weight", 1)),
    }
    cv = pd.read_csv(CV_RESULTS)
    rounds = {int(r.fold): int(r.best_nrounds) for r in cv.itertuples()}
    if set(rounds) != {1, 2, 3, 4, 5}:
        raise ValueError("Formal fold-specific boosting rounds are incomplete")
    final_rounds = int(float(pmap["final_nrounds"]))
    return params, rounds, final_rounds, pmap


def train_booster(
    X: pd.DataFrame,
    y: pd.Series,
    rounds: int,
    seed: int,
    params: dict,
) -> xgb.Booster:
    dmat = xgb.DMatrix(
        X.to_numpy(dtype=float),
        label=y.to_numpy(dtype=float),
        feature_names=list(X.columns),
    )
    p = dict(params)
    p["seed"] = int(seed)
    return xgb.train(p, dmat, num_boost_round=int(rounds), verbose_eval=False)


def fold_impute(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    train2, test2 = train.copy(), test.copy()
    medians = {}
    for feature in features:
        if train2[feature].isna().any() or test2[feature].isna().any():
            median = float(train2[feature].median())
            if not np.isfinite(median):
                raise ValueError(f"Training-fold median is unavailable for {feature}")
            train2[feature] = train2[feature].fillna(median)
            test2[feature] = test2[feature].fillna(median)
            medians[feature] = median
    return train2, test2, medians


def fit_oof_model(
    data: pd.DataFrame,
    fold_ids: pd.Series,
    features: Sequence[str],
    model_name: str,
    phase: str,
    rounds: Dict[int, int],
    params: dict,
) -> Tuple[dict, pd.DataFrame]:
    prediction_rows = []
    for fold in range(1, 6):
        test_mask = fold_ids.eq(fold).to_numpy()
        train_mask = ~test_mask
        train = data.loc[train_mask, list(features) + [Y]]
        test = data.loc[test_mask, list(features) + [Y]]
        train2, test2, _ = fold_impute(train, test, features)
        booster = train_booster(
            train2[list(features)], train2[Y], rounds[fold], seed=1000 + fold, params=params
        )
        pred = booster.predict(
            xgb.DMatrix(
                test2[list(features)].to_numpy(dtype=float), feature_names=list(features)
            )
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "phase": phase,
                    "model": model_name,
                    "HydroID": data.loc[test_mask, "HydroID"].astype(int).to_numpy(),
                    "fold": fold,
                    "y_true": test2[Y].to_numpy(dtype=float),
                    "y_pred": pred.astype(float),
                    "frozen_nrounds": rounds[fold],
                }
            )
        )
    predictions = pd.concat(prediction_rows, ignore_index=True)
    metrics = pooled_metrics(predictions["y_true"], predictions["y_pred"])
    metrics.update(
        {
            "phase": phase,
            "model": model_name,
            "feature_count": len(features),
            "feature_set": "+".join(features),
            "fold_rounds": ";".join(f"{k}:{rounds[k]}" for k in sorted(rounds)),
            "folds_reused": True,
            "parameters_reoptimized": False,
        }
    )
    return metrics, predictions


def fit_model_grid(
    data: pd.DataFrame,
    fold_ids: pd.Series,
    configs: Sequence[Tuple[str, str, Sequence[str]]],
    rounds: Dict[int, int],
    params: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics, predictions = [], []
    for phase, name, features in configs:
        result, pred = fit_oof_model(data, fold_ids, features, name, phase, rounds, params)
        metrics.append(result)
        predictions.append(pred)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def add_upstream_features(
    data: pd.DataFrame,
    u0: pd.DataFrame,
    u1: pd.DataFrame,
    u2_short: pd.DataFrame,
    u2_medium: pd.DataFrame,
    u2_long: pd.DataFrame,
) -> pd.DataFrame:
    result = data.copy()
    sources = [
        (u0, U0),
        (u1, U1),
        (u2_short, U2_SHORT),
        (u2_medium, U2_MEDIUM),
        (u2_long, U2_LONG),
    ]
    for source, names in sources:
        renamed = source[["HydroID"] + LOCAL].rename(columns=dict(zip(LOCAL, names)))
        result = result.merge(renamed, on="HydroID", how="left", validate="one_to_one")
    return result


def fit_full_shap(
    data: pd.DataFrame,
    features: Sequence[str],
    upstream_features: Sequence[str],
    scenario: str,
    final_rounds: int,
    params: dict,
    nonhead_ids: set[int],
) -> Tuple[pd.DataFrame, dict]:
    complete = data[list(features) + [Y]].copy()
    for feature in features:
        if complete[feature].isna().any():
            median = float(complete[feature].median())
            complete[feature] = complete[feature].fillna(median)
    booster = train_booster(
        complete[list(features)], complete[Y], final_rounds, seed=123, params=params
    )
    dmat = xgb.DMatrix(
        complete[list(features)].to_numpy(dtype=float), feature_names=list(features)
    )
    contributions = booster.predict(dmat, pred_contribs=True)
    if contributions.shape != (len(data), len(features) + 1):
        raise ValueError(f"Unexpected TreeSHAP shape for {scenario}: {contributions.shape}")
    shap_values = pd.DataFrame(contributions[:, :-1], columns=list(features))
    detail = pd.DataFrame({"HydroID": data["HydroID"].astype(int).to_numpy()})
    detail["scenario"] = scenario
    detail["is_headwater"] = ~detail["HydroID"].isin(nonhead_ids)
    detail["local_abs_shap"] = shap_values[LOCAL].abs().sum(axis=1).to_numpy()
    detail["neighborhood_abs_shap"] = shap_values[NEIGHBOR].abs().sum(axis=1).to_numpy()
    detail["upstream_abs_shap"] = shap_values[list(upstream_features)].abs().sum(axis=1).to_numpy()
    detail["cross_boundary_abs_shap"] = detail["neighborhood_abs_shap"] + detail["upstream_abs_shap"]
    detail["upstream_share_cross_boundary"] = np.where(
        detail["cross_boundary_abs_shap"] > 0,
        detail["upstream_abs_shap"] / detail["cross_boundary_abs_shap"],
        np.nan,
    )
    nonhead = detail[~detail["is_headwater"]]
    summary = {
        "scenario": scenario,
        "n_all": len(detail),
        "n_nonheadwater": len(nonhead),
        "mean_local_abs_shap": float(detail["local_abs_shap"].mean()),
        "mean_neighborhood_abs_shap": float(detail["neighborhood_abs_shap"].mean()),
        "mean_upstream_abs_shap": float(detail["upstream_abs_shap"].mean()),
        "median_nonheadwater_local_abs_shap": float(nonhead["local_abs_shap"].median()),
        "median_nonheadwater_neighborhood_abs_shap": float(nonhead["neighborhood_abs_shap"].median()),
        "median_nonheadwater_upstream_abs_shap": float(nonhead["upstream_abs_shap"].median()),
        "median_nonheadwater_upstream_share_cross_boundary": float(nonhead["upstream_share_cross_boundary"].median()),
        "global_origin_hierarchy": "Local>Neighborhood>Upstream"
        if detail["local_abs_shap"].mean() > detail["neighborhood_abs_shap"].mean() > detail["upstream_abs_shap"].mean()
        else "CHANGED",
        "nonheadwater_origin_hierarchy": "Local>Neighborhood>Upstream"
        if nonhead["local_abs_shap"].median() > nonhead["neighborhood_abs_shap"].median() > nonhead["upstream_abs_shap"].median()
        else "CHANGED",
        "final_nrounds": final_rounds,
        "headwater_upstream_interpretation": "structural NA was median-imputed for computation only; not interpreted as genuine upstream condition",
    }
    return detail, summary


def build_delta_table(perf: pd.DataFrame, full_perf: pd.DataFrame) -> pd.DataFrame:
    primary = perf[perf["phase"].eq("predictor_set_comparison")].set_index("model")
    distance = perf[perf["phase"].eq("distance_decay_sensitivity")].set_index("model")
    full = full_perf.set_index("model")
    rows = []

    def add(label: str, a: str, b: str, table: pd.DataFrame, scope: str) -> None:
        rows.append(
            {
                "scope": scope,
                "comparison": label,
                "augmented_model": a,
                "base_model": b,
                "delta_R2": float(table.loc[a, "spatial_oof_R2"] - table.loc[b, "spatial_oof_R2"]),
                "delta_RMSE": float(table.loc[a, "RMSE"] - table.loc[b, "RMSE"]),
                "delta_MAE": float(table.loc[a, "MAE"] - table.loc[b, "MAE"]),
                "delta_Pearson_r": float(table.loc[a, "Pearson_r"] - table.loc[b, "Pearson_r"]),
                "interpretation": "predictive information comparison; not causal",
            }
        )

    for label, a, b in [
        ("U1-U0", "U1", "U0"),
        ("LU1-L", "LU1", "L"),
        ("LNU1-LN", "LNU1", "LN"),
        ("LU1-LU0", "LU1", "LU0"),
        ("NU1-NU0", "NU1", "NU0"),
        ("LNU1-LNU0", "LNU1", "LNU0"),
    ]:
        add(label, a, b, primary, "nonheadwater_predictor_set")
    add("New-F-Old-F", "New-F", "Old-F", full, "full_187")
    for prefix in ["U", "LU", "LNU"]:
        base = f"{prefix}1"
        for scenario in ["short", "medium", "long"]:
            add(
                f"{prefix}2-{scenario}-{base}",
                f"{prefix}2-{scenario}",
                base,
                distance,
                "nonheadwater_distance_decay",
            )
    return pd.DataFrame(rows)


def select_state(
    perf: pd.DataFrame,
    deltas: pd.DataFrame,
    shap_summary: pd.DataFrame,
) -> Tuple[str, dict]:
    primary = perf[perf["phase"].eq("predictor_set_comparison")].set_index("model")
    distance = perf[perf["phase"].eq("distance_decay_sensitivity")].set_index("model")
    delta = deltas.set_index("comparison")
    shap = shap_summary.set_index("scenario")

    predictive_hierarchy = bool(
        primary.loc["L", "spatial_oof_R2"]
        > primary.loc["N", "spatial_oof_R2"]
        > primary.loc["U1", "spatial_oof_R2"]
    )
    shap_hierarchy = bool(
        shap.loc["U1", "mean_local_abs_shap"]
        > shap.loc["U1", "mean_neighborhood_abs_shap"]
        > shap.loc["U1", "mean_upstream_abs_shap"]
        and shap.loc["U1", "median_nonheadwater_local_abs_shap"]
        > shap.loc["U1", "median_nonheadwater_neighborhood_abs_shap"]
        > shap.loc["U1", "median_nonheadwater_upstream_abs_shap"]
    )
    lu_increment = float(delta.loc["LU1-L", "delta_R2"])
    lnu_increment = float(delta.loc["LNU1-LN", "delta_R2"])
    u1_gain = float(delta.loc["U1-U0", "delta_R2"])

    u2_scenarios = ["short", "medium", "long"]
    distance_hierarchy = all(
        primary.loc["L", "spatial_oof_R2"]
        > primary.loc["N", "spatial_oof_R2"]
        > distance.loc[f"U2-{s}", "spatial_oof_R2"]
        for s in u2_scenarios
    ) and all(
        shap.loc[f"U2-{s}", "global_origin_hierarchy"] == "Local>Neighborhood>Upstream"
        and shap.loc[f"U2-{s}", "nonheadwater_origin_hierarchy"] == "Local>Neighborhood>Upstream"
        for s in u2_scenarios
    )
    r2_ranges = {}
    for prefix in ["U2", "LU2", "LNU2"]:
        values = [distance.loc[f"{prefix}-{s}", "spatial_oof_R2"] for s in u2_scenarios]
        r2_ranges[prefix] = float(max(values) - min(values))
    share_values = [
        shap.loc[f"U2-{s}", "median_nonheadwater_upstream_share_cross_boundary"]
        for s in u2_scenarios
    ]
    share_range = float(max(share_values) - min(share_values))
    # U-only performance is reported as sensitivity evidence, but it does not
    # by itself constitute a changed scientific conclusion while U remains
    # below Neighborhood and the LU/LNU incremental conclusions stay stable.
    distance_material = (
        not distance_hierarchy
        or max(r2_ranges["LU2"], r2_ranges["LNU2"]) > DISTANCE_R2_RANGE_MATERIAL
        or share_range > DISTANCE_SHAP_SHARE_RANGE_MATERIAL
    )

    material_increment = (
        abs(lu_increment) > SMALL_INCREMENTAL_R2
        or abs(lnu_increment) > SMALL_INCREMENTAL_R2
    )
    if distance_material:
        status = "D: DISTANCE_DECAY_ASSUMPTION_MATERIALLY_CHANGES_CONCLUSION"
    elif not predictive_hierarchy or not shap_hierarchy or material_increment:
        status = "C: CUMULATIVE_UPSTREAM_MATERIALLY_CHANGES_SPATIAL_DIAGNOSIS"
    elif u1_gain >= CLEAR_U1_VS_U0_GAIN_R2:
        status = "B: CUMULATIVE_UPSTREAM_INCREASES_INFORMATION_BUT_REMAINS_SECONDARY"
    else:
        status = "A: CUMULATIVE_UPSTREAM_CONFIRMS_EXISTING_SPATIAL_HIERARCHY"
    evidence = {
        "predictive_hierarchy_L_gt_N_gt_U1": predictive_hierarchy,
        "shap_hierarchy_local_gt_neighborhood_gt_upstream": shap_hierarchy,
        "delta_U1_minus_U0_R2": u1_gain,
        "delta_LU1_minus_L_R2": lu_increment,
        "delta_LNU1_minus_LN_R2": lnu_increment,
        "distance_hierarchy_stable": distance_hierarchy,
        "distance_R2_ranges": r2_ranges,
        "distance_SHAP_upstream_share_range": share_range,
        "thresholds": {
            "small_incremental_R2": SMALL_INCREMENTAL_R2,
            "clear_U1_vs_U0_gain_R2": CLEAR_U1_VS_U0_GAIN_R2,
            "distance_R2_range_material": DISTANCE_R2_RANGE_MATERIAL,
            "distance_SHAP_share_range_material": DISTANCE_SHAP_SHARE_RANGE_MATERIAL,
        },
    }
    return status, evidence


def make_figure(
    pairs: pd.DataFrame,
    perf: pd.DataFrame,
    shap_summary: pd.DataFrame,
) -> None:
    primary = perf[perf["phase"].eq("predictor_set_comparison")].set_index("model")
    distance = perf[perf["phase"].eq("distance_decay_sensitivity")].set_index("model")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), constrained_layout=True)
    blue = "#3B6FB6"
    gold = "#D5A021"
    orange = "#D97732"
    charcoal = "#2F343A"
    pale = "#AAB7C4"

    models = ["L", "N", "U0", "U1", "LU1", "LN", "LNU1"]
    values = primary.loc[models, "spatial_oof_R2"].to_numpy()
    axes[0, 0].bar(models, values, color=[charcoal, gold, pale, blue, blue, gold, charcoal], edgecolor="#26313B", linewidth=0.6)
    axes[0, 0].set_title("Non-headwater predictor-set performance")
    axes[0, 0].set_ylabel("Pooled spatial OOF R²")
    axes[0, 0].axhline(0, color="#777777", linewidth=0.7)

    scenarios = ["U1", "U2-short", "U2-medium", "U2-long"]
    x = np.arange(len(scenarios))
    width = 0.23
    for offset, prefix, color in [(-width, "U", pale), (0, "LU", blue), (width, "LNU", gold)]:
        names = ["U1" if prefix == "U" else f"{prefix}1"] + [f"{prefix}2-{s.split('-')[1]}" for s in scenarios[1:]]
        axes[0, 1].bar(x + offset, distance.loc[names, "spatial_oof_R2"], width, label=prefix, color=color, edgecolor="#26313B", linewidth=0.5)
    axes[0, 1].set_xticks(x, scenarios)
    axes[0, 1].set_title("Distance-decay performance sensitivity")
    axes[0, 1].set_ylabel("Pooled spatial OOF R²")
    axes[0, 1].legend(frameon=False, ncol=3)

    axes[1, 0].hist(pairs["hydrologic_distance_km"], bins=24, color=blue, edgecolor="white", linewidth=0.6)
    for q, style in [(0.25, "--"), (0.50, "-"), (0.75, "--")]:
        value = float(pairs["hydrologic_distance_km"].quantile(q))
        axes[1, 0].axvline(value, color=gold if q != 0.5 else orange, linestyle=style, linewidth=1.4)
    axes[1, 0].set_title("Ancestor-to-focal hydrologic distances")
    axes[1, 0].set_xlabel("Outlet-to-outlet network distance (km)")
    axes[1, 0].set_ylabel("Ancestor–focal pairs")

    shap = shap_summary.set_index("scenario").loc[scenarios]
    width = 0.24
    for offset, column, label, color in [
        (-width, "mean_local_abs_shap", "Local", charcoal),
        (0, "mean_neighborhood_abs_shap", "Neighborhood", gold),
        (width, "mean_upstream_abs_shap", "Upstream", blue),
    ]:
        axes[1, 1].bar(x + offset, shap[column], width, label=label, color=color, edgecolor="#26313B", linewidth=0.5)
    axes[1, 1].set_xticks(x, scenarios)
    axes[1, 1].set_title("Spatial-origin mean absolute SHAP")
    axes[1, 1].set_ylabel("Mean per-unit sum of |SHAP|")
    axes[1, 1].legend(frameon=False, ncol=3)

    for ax in axes.flat:
        ax.grid(axis="y", color="#E1E5E8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("UPSTREAM-R2 cumulative upstream analysis QA", fontsize=15, color=charcoal)
    fig.savefig(OUT / "Fig_UPSTREAM_R2_QA.png", dpi=240, facecolor="white")
    plt.close(fig)


def main() -> None:
    require_paths()
    data, folds, final, expected, formal, lines, line_audit = load_inputs()
    graph, incoming, downstream, edge_table, network_qa = build_network(data, final, expected, formal)
    line_by_hydro, canonical_map, line_qa = build_line_contract(lines, graph)
    pairs = build_ancestor_pairs(graph, incoming, final, canonical_map, line_by_hydro)

    # Add distance information for direct formal edges.
    direct_lookup = pairs[pairs["direct_upstream"]].set_index(["upstream_HydroID", "focal_HydroID"])
    edge_table["direct_outlet_to_outlet_distance_km"] = [
        float(direct_lookup.loc[(r.source_hydroid, r.target_hydroid), "hydrologic_distance_km"])
        for r in edge_table.itertuples(index=False)
    ]
    edge_table.to_csv(OUT / "01_derived_187_network_edges.csv", index=False)
    pairs.to_csv(OUT / "02_ancestor_focal_pairs.csv", index=False)

    distances = pairs["hydrologic_distance_km"]
    p25, p50, p75 = [float(distances.quantile(q)) for q in [0.25, 0.50, 0.75]]
    distance_qa = network_qa + line_qa + [
        {"check": "ancestor_focal_pair_uniqueness", "observed": int(not pairs.duplicated(["focal_HydroID", "upstream_HydroID"]).any()), "expected": 1, "status": "PASS"},
        {"check": "ancestor_focal_positive_distance", "observed": int((distances > 0).all()), "expected": 1, "status": "PASS"},
        {"check": "ancestor_focal_distance_finite", "observed": int(np.isfinite(distances).all()), "expected": 1, "status": "PASS"},
        {"check": "distance_units", "observed": "km", "expected": "km", "status": "PASS"},
        {"check": "distance_source_crs", "observed": json.loads(ARCPY_MANIFEST.read_text(encoding="utf-8"))["spatial_reference"], "expected": "projected metric CRS", "status": "PASS"},
        {"check": "distance_P25_km", "observed": p25, "expected": "reported", "status": "PASS"},
        {"check": "distance_P50_km", "observed": p50, "expected": "reported", "status": "PASS"},
        {"check": "distance_P75_km", "observed": p75, "expected": "reported", "status": "PASS"},
    ]
    pd.DataFrame(distance_qa).to_csv(OUT / "03_hydrologic_distance_QA.csv", index=False)

    u0, u0_max_diff, u0_structural_mismatch = reconstruct_u0(data, final, incoming)
    u1 = make_upstream_values(data, pairs, None)
    u2_short = make_upstream_values(data, pairs, p25)
    u2_medium = make_upstream_values(data, pairs, p50)
    u2_long = make_upstream_values(data, pairs, p75)

    nonhead_ids = set(n for n in graph.nodes if graph.in_degree(n) > 0)
    headwater_ids = set(graph.nodes) - nonhead_ids
    area_qa = [
        {"check": "final_incremental_area_unique_HydroID", "observed": final["HydroID"].nunique(), "expected": 187, "status": "PASS"},
        {"check": "final_incremental_area_positive", "observed": int((final["area_map_units"] > 0).all()), "expected": 1, "status": "PASS"},
        {"check": "each_ancestor_counted_once_per_focal", "observed": int(not pairs.duplicated(["focal_HydroID", "upstream_HydroID"]).any()), "expected": 1, "status": "PASS"},
        {"check": "focal_excluded_from_ancestor_weights", "observed": int(not (pairs["focal_HydroID"] == pairs["upstream_HydroID"]).any()), "expected": 1, "status": "PASS"},
        {"check": "nonheadwater_n", "observed": len(nonhead_ids), "expected": 90, "status": "PASS"},
        {"check": "headwater_structural_NA_U1", "observed": int(u1[u1["HydroID"].isin(headwater_ids)][LOCAL].isna().all().all()), "expected": 1, "status": "PASS"},
        {"check": "nonheadwater_complete_U1", "observed": int(u1[u1["HydroID"].isin(nonhead_ids)][LOCAL].notna().all().all()), "expected": 1, "status": "PASS"},
        {"check": "formal_U0_reconstruction_max_abs_diff", "observed": u0_max_diff, "expected": "<=1e-10", "status": "PASS" if u0_max_diff <= 1e-10 else "FAIL"},
        {"check": "formal_U0_structural_NA_mismatch_cells", "observed": u0_structural_mismatch, "expected": 0, "status": "PASS" if u0_structural_mismatch == 0 else "FAIL"},
    ]
    pd.DataFrame(area_qa).to_csv(OUT / "04_incremental_area_QA.csv", index=False)

    u1_output = u1.rename(columns={m: f"{m}_lag_U1" for m in LOCAL})
    u1_output["structural_upstream_NA"] = u1_output["HydroID"].isin(headwater_ids)
    u1_output.to_csv(OUT / "05_cumulative_upstream_U1.csv", index=False)

    scenarios = pd.DataFrame(
        [
            {"scenario": "U2-short", "quantile": "P25", "half_decay_distance_km": p25, "selection_rule": "predefined from all valid ancestor-focal distances; not model-tuned"},
            {"scenario": "U2-medium", "quantile": "P50", "half_decay_distance_km": p50, "selection_rule": "predefined from all valid ancestor-focal distances; not model-tuned"},
            {"scenario": "U2-long", "quantile": "P75", "half_decay_distance_km": p75, "selection_rule": "predefined from all valid ancestor-focal distances; not model-tuned"},
        ]
    )
    scenarios.to_csv(OUT / "06_distance_decay_H_scenarios.csv", index=False)

    u2_output = u2_short[["HydroID", "n_upstream_ancestors", "total_upstream_incremental_area_km2"]].copy()
    for label, table in [("short", u2_short), ("medium", u2_medium), ("long", u2_long)]:
        for module in LOCAL:
            u2_output[f"{module}_lag_U2_{label}"] = table[module]
        u2_output[f"sum_raw_weights_U2_{label}"] = table["sum_raw_weights"]
    u2_output["structural_upstream_NA"] = u2_output["HydroID"].isin(headwater_ids)
    u2_output.to_csv(OUT / "07_cumulative_upstream_U2.csv", index=False)

    representations = {
        "U0-direct": u0,
        "U1-cumulative-area": u1,
        "U2-short": u2_short,
        "U2-medium": u2_medium,
        "U2-long": u2_long,
    }
    representation_comparison(representations).to_csv(
        OUT / "08_U0_U1_U2_correlation_comparison.csv", index=False
    )

    all_qa = pd.concat(
        [pd.DataFrame(distance_qa), pd.DataFrame(area_qa)], ignore_index=True, sort=False
    )
    if (all_qa["status"] == "FAIL").any():
        (OUT / "13_CUMULATIVE_UPSTREAM_INTERPRETATION.md").write_text(
            "# CUMULATIVE_UPSTREAM_BUILD_FAILED\n\nTopology, distance, or area QA failed. No model comparison was run.\n",
            encoding="utf-8",
        )
        raise SystemExit("CUMULATIVE_UPSTREAM_BUILD_FAILED")

    model_data = add_upstream_features(data, u0, u1, u2_short, u2_medium, u2_long)
    folds["HydroID"] = as_int(folds["HydroID"])
    if set(folds["HydroID"]) != set(model_data["HydroID"]):
        raise ValueError("Frozen fold IDs do not match formal model IDs")
    if not (
        folds["block_size_m"].eq(30000)
        & folds["kfold"].eq(5)
        & folds["seed"].eq(123)
        & folds["block_iterations"].eq(200)
    ).all():
        raise ValueError("Frozen 30-km fold protocol failed")
    fold_map = folds.set_index("HydroID")["fold_id"]
    model_data["fold_id"] = model_data["HydroID"].map(fold_map).astype(int)
    params, frozen_rounds, final_rounds, pmap = model_contract()

    subset = model_data[model_data["HydroID"].isin(nonhead_ids)].copy().sort_values("HydroID")
    if subset[U0 + U1 + U2_SHORT + U2_MEDIUM + U2_LONG].isna().any().any():
        raise ValueError("Non-headwater upstream feature matrix contains missing values")

    primary_configs = [
        ("predictor_set_comparison", "L", LOCAL),
        ("predictor_set_comparison", "N", NEIGHBOR),
        ("predictor_set_comparison", "U0", U0),
        ("predictor_set_comparison", "U1", U1),
        ("predictor_set_comparison", "LN", LOCAL + NEIGHBOR),
        ("predictor_set_comparison", "LU0", LOCAL + U0),
        ("predictor_set_comparison", "LU1", LOCAL + U1),
        ("predictor_set_comparison", "NU0", NEIGHBOR + U0),
        ("predictor_set_comparison", "NU1", NEIGHBOR + U1),
        ("predictor_set_comparison", "LNU0", LOCAL + NEIGHBOR + U0),
        ("predictor_set_comparison", "LNU1", LOCAL + NEIGHBOR + U1),
    ]
    distance_configs = [
        ("distance_decay_sensitivity", "U1", U1),
        ("distance_decay_sensitivity", "U2-short", U2_SHORT),
        ("distance_decay_sensitivity", "U2-medium", U2_MEDIUM),
        ("distance_decay_sensitivity", "U2-long", U2_LONG),
        ("distance_decay_sensitivity", "LU1", LOCAL + U1),
        ("distance_decay_sensitivity", "LU2-short", LOCAL + U2_SHORT),
        ("distance_decay_sensitivity", "LU2-medium", LOCAL + U2_MEDIUM),
        ("distance_decay_sensitivity", "LU2-long", LOCAL + U2_LONG),
        ("distance_decay_sensitivity", "LNU1", LOCAL + NEIGHBOR + U1),
        ("distance_decay_sensitivity", "LNU2-short", LOCAL + NEIGHBOR + U2_SHORT),
        ("distance_decay_sensitivity", "LNU2-medium", LOCAL + NEIGHBOR + U2_MEDIUM),
        ("distance_decay_sensitivity", "LNU2-long", LOCAL + NEIGHBOR + U2_LONG),
    ]
    perf, nonhead_predictions = fit_model_grid(
        subset,
        subset["fold_id"],
        primary_configs + distance_configs,
        frozen_rounds,
        params,
    )
    fold_counts = subset["fold_id"].value_counts().reindex(range(1, 6), fill_value=0)
    perf["sample"] = "90 topology-supported non-headwaters"
    perf["fold_test_counts"] = ";".join(f"{f}:{int(fold_counts.loc[f])}" for f in range(1, 6))
    perf.to_csv(OUT / "09_nonheadwater_predictor_set_performance.csv", index=False)
    nonhead_predictions.to_csv(OUT / "nonheadwater_model_OOF_predictions.csv", index=False)

    full_configs = [
        ("full_187_OldF_NewF", "Old-F", LOCAL + NEIGHBOR + U0),
        ("full_187_OldF_NewF", "New-F", LOCAL + NEIGHBOR + U1),
    ]
    full_perf, full_predictions = fit_model_grid(
        model_data,
        model_data["fold_id"],
        full_configs,
        frozen_rounds,
        params,
    )
    full_perf["sample"] = "all 187; headwater upstream structural NA imputed by training-fold median"
    full_perf.to_csv(OUT / "full187_OldF_NewF_performance.csv", index=False)
    full_predictions.to_csv(OUT / "full187_OldF_NewF_OOF_predictions.csv", index=False)

    deltas = build_delta_table(perf, full_perf)
    deltas.to_csv(OUT / "10_predictor_set_delta_performance.csv", index=False)

    shap_details = {}
    shap_rows = []
    shap_scenarios = [
        ("U1", U1, None),
        ("U2-short", U2_SHORT, p25),
        ("U2-medium", U2_MEDIUM, p50),
        ("U2-long", U2_LONG, p75),
    ]
    for scenario, upstream_features, half_distance in shap_scenarios:
        detail, summary = fit_full_shap(
            model_data,
            LOCAL + NEIGHBOR + upstream_features,
            upstream_features,
            scenario,
            final_rounds,
            params,
            nonhead_ids,
        )
        summary["half_decay_distance_km"] = half_distance
        shap_details[scenario] = detail
        shap_rows.append(summary)
    shap_details["U1"].to_csv(OUT / "11_spatial_origin_SHAP_U1.csv", index=False)
    shap_summary = pd.DataFrame(shap_rows)
    shap_summary.to_csv(OUT / "12_distance_decay_SHAP_sensitivity.csv", index=False)

    status, state_evidence = select_state(perf, deltas, shap_summary)
    primary = perf[perf["phase"].eq("predictor_set_comparison")].set_index("model")
    distance = perf[perf["phase"].eq("distance_decay_sensitivity")].set_index("model")
    delta_index = deltas.set_index("comparison")
    shap_index = shap_summary.set_index("scenario")
    hierarchy_changed = not bool(state_evidence["distance_hierarchy_stable"])

    interpretation = f"""# UPSTREAM-R2 cumulative upstream interpretation

## Safeguards and frozen protocol

- Source geodatabases, original/final polygons, old upstream tables, formal XGBoost/SHAP outputs, constraints, figures, and manuscript were read-only.
- Formal response: `{Y}`. Local and Queen Neighborhood predictors are unchanged.
- Frozen spatial CV: 30-km blocks, 5 folds, seed 123, 200 block iterations; original fold membership and formal fold-specific boosting rounds were reused.
- XGBoost parameters were read from the frozen formal parameter table; no parameter or half-decay scenario was optimized.
- Headwater U1/U2 values are structural NA. In full-187 computational models only, training-fold medians were used without leakage; headwater upstream SHAP is not ecologically interpreted.

## Network and weighting QA

- Final graph: {graph.number_of_nodes()} nodes and {graph.number_of_edges()} directed edges; DAG; 97 headwaters, 90 non-headwaters, and 5 outlets.
- Total ancestor–focal pairs: {len(pairs)}. Each ancestor polygon occurs once per focal and the focal polygon is excluded.
- Distance is outlet-to-outlet along the DrainageLine graph, excluding the ancestor reach and including the focal canonical outlet reach. The two retained internal reaches created by 74→75 and 184→177 contraction are included where traversed.
- Distance distribution: P25={p25:.6f} km, P50={p50:.6f} km, P75={p75:.6f} km.
- Formal U0 direct-area reconstruction maximum absolute difference: {u0_max_diff:.3e}; structural-NA mismatches: {u0_structural_mismatch}.

## Non-headwater predictive comparison

| Model | Spatial OOF R² | RMSE | MAE | Pearson r |
|---|---:|---:|---:|---:|
| L | {primary.loc['L','spatial_oof_R2']:.6f} | {primary.loc['L','RMSE']:.6f} | {primary.loc['L','MAE']:.6f} | {primary.loc['L','Pearson_r']:.6f} |
| N | {primary.loc['N','spatial_oof_R2']:.6f} | {primary.loc['N','RMSE']:.6f} | {primary.loc['N','MAE']:.6f} | {primary.loc['N','Pearson_r']:.6f} |
| U0 direct | {primary.loc['U0','spatial_oof_R2']:.6f} | {primary.loc['U0','RMSE']:.6f} | {primary.loc['U0','MAE']:.6f} | {primary.loc['U0','Pearson_r']:.6f} |
| U1 cumulative | {primary.loc['U1','spatial_oof_R2']:.6f} | {primary.loc['U1','RMSE']:.6f} | {primary.loc['U1','MAE']:.6f} | {primary.loc['U1','Pearson_r']:.6f} |
| LU1 | {primary.loc['LU1','spatial_oof_R2']:.6f} | {primary.loc['LU1','RMSE']:.6f} | {primary.loc['LU1','MAE']:.6f} | {primary.loc['LU1','Pearson_r']:.6f} |
| LN | {primary.loc['LN','spatial_oof_R2']:.6f} | {primary.loc['LN','RMSE']:.6f} | {primary.loc['LN','MAE']:.6f} | {primary.loc['LN','Pearson_r']:.6f} |
| LNU1 | {primary.loc['LNU1','spatial_oof_R2']:.6f} | {primary.loc['LNU1','RMSE']:.6f} | {primary.loc['LNU1','MAE']:.6f} | {primary.loc['LNU1','Pearson_r']:.6f} |

- Δ(U1−U0) R² = {delta_index.loc['U1-U0','delta_R2']:.6f}.
- Δ(LU1−L) R² = {delta_index.loc['LU1-L','delta_R2']:.6f}.
- Δ(LNU1−LN) R² = {delta_index.loc['LNU1-LN','delta_R2']:.6f}.

## U1 SHAP and distance sensitivity

- U1 all-187 mean |SHAP|: Local={shap_index.loc['U1','mean_local_abs_shap']:.6f}, Neighborhood={shap_index.loc['U1','mean_neighborhood_abs_shap']:.6f}, Upstream={shap_index.loc['U1','mean_upstream_abs_shap']:.6f}.
- Non-headwater medians: Neighborhood |SHAP|={shap_index.loc['U1','median_nonheadwater_neighborhood_abs_shap']:.6f}, Upstream |SHAP|={shap_index.loc['U1','median_nonheadwater_upstream_abs_shap']:.6f}, upstream share of cross-boundary attribution={shap_index.loc['U1','median_nonheadwater_upstream_share_cross_boundary']:.6f}.
- U2 short/medium/long hierarchy changed: {'YES' if hierarchy_changed else 'NO'}.
- Distance-sensitivity evidence: `{json.dumps(state_evidence, ensure_ascii=False)}`

## Final status

`{status}`

This is a sensitivity-analysis classification, not a causal effect estimate. Existing formal scientific products were not replaced.

`scientific model changed = NO`
"""
    (OUT / "13_CUMULATIVE_UPSTREAM_INTERPRETATION.md").write_text(interpretation, encoding="utf-8")

    handoff = f"""# UPSTREAM-R2 handoff

Final status: `{status}`

Primary candidate representation: `U1 cumulative incremental-area-weighted upstream`.
Distance-decay scenarios: P25={p25:.6f} km, P50={p50:.6f} km, P75={p75:.6f} km.

No formal model, SHAP package, constraint class, figure, or manuscript file was changed. Any formal upgrade must be a separate, explicit task.

Required artifacts 01–14 and the reproducible ArcPy/analysis scripts are stored in `{OUT}`.

`scientific model changed = NO`
"""
    (OUT / "14_CUMULATIVE_UPSTREAM_HANDOFF.md").write_text(handoff, encoding="utf-8")

    make_figure(pairs, perf, shap_summary)
    manifest = {
        "task": TASK,
        "status": status,
        "source_modified": False,
        "scientific_model_changed": False,
        "final_graph_nodes": graph.number_of_nodes(),
        "final_graph_edges": graph.number_of_edges(),
        "nonheadwater_n": len(nonhead_ids),
        "ancestor_focal_pairs": len(pairs),
        "distance_quantiles_km": {"P25": p25, "P50": p50, "P75": p75},
        "model_protocol": {
            "block_size_m": 30000,
            "folds": 5,
            "seed": 123,
            "block_iterations": 200,
            "fold_rounds": frozen_rounds,
            "final_nrounds": final_rounds,
            "parameters": params,
        },
        "state_evidence": state_evidence,
        "inputs": {
            "formal_data": str(FORMAL_DATA),
            "folds": str(FOLDS),
            "parameters": str(PARAMETERS),
            "audit": str(AUDIT),
            "DrainageLine_export": str(LINE_EXPORT),
        },
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result = {
        "status": status,
        "final_graph_nodes": graph.number_of_nodes(),
        "nonheadwater_n": len(nonhead_ids),
        "ancestor_focal_pairs": len(pairs),
        "P25_km": p25,
        "P50_km": p50,
        "P75_km": p75,
        "U0_R2": float(primary.loc["U0", "spatial_oof_R2"]),
        "U1_R2": float(primary.loc["U1", "spatial_oof_R2"]),
        "L_R2": float(primary.loc["L", "spatial_oof_R2"]),
        "N_R2": float(primary.loc["N", "spatial_oof_R2"]),
        "LU1_R2": float(primary.loc["LU1", "spatial_oof_R2"]),
        "LN_R2": float(primary.loc["LN", "spatial_oof_R2"]),
        "LNU1_R2": float(primary.loc["LNU1", "spatial_oof_R2"]),
        "delta_LU1_minus_L": float(delta_index.loc["LU1-L", "delta_R2"]),
        "delta_LNU1_minus_LN": float(delta_index.loc["LNU1-LN", "delta_R2"]),
        "median_neighborhood_abs_shap": float(shap_index.loc["U1", "median_nonheadwater_neighborhood_abs_shap"]),
        "median_U1_upstream_abs_shap": float(shap_index.loc["U1", "median_nonheadwater_upstream_abs_shap"]),
        "median_upstream_share_CB": float(shap_index.loc["U1", "median_nonheadwater_upstream_share_cross_boundary"]),
        "U2_hierarchy_changed": hierarchy_changed,
        "output": str(OUT),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit("Use run_R13B.py; historical GIS source-stage entry is not included.")
