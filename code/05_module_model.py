"""Recompute the corrected 21-feature formal U1 model and TreeSHAP. Fixed historical training contract."""
from __future__ import annotations

import hashlib
import os
import json
import math
import platform
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb


# ============================================================
# 0. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
if not os.environ.get("EEQI_WORK"):
    raise RuntimeError("Use python run.py to start the workflow.")
WORK = Path(os.environ["EEQI_WORK"]).resolve(strict=True)
if WORK == ROOT or ROOT in WORK.parents:
    raise RuntimeError("Use a new directory outside the release.")
INPUT = WORK
CURRENT_21P = INPUT / "05_SPATIAL_CONTEXT" / "01_cumulative_U1_21predictor_table.csv"
OUT = WORK / "07_MODEL_RESULTS" / "module_model_formal_U1"
HANDOFF = OUT / "FORMAL_U1_PYTHON_REPRODUCTION_HANDOFF.md"
CONTRACTS = ROOT / "data" / "03_AUTHORITY_CONTRACTS"
PRIMARY = CONTRACTS / "Part4_primary"

FOLDS = PRIMARY / (
    "EEQI_min_max_program_area_weighted_"
    "primary_no_downstream_"
    "Spatial_block_fold_assignment.csv"
)

PARAMETERS = PRIMARY / (
    "EEQI_min_max_program_area_weighted_"
    "primary_no_downstream_"
    "XGBoost_parameter_settings_final.csv"
)

CV_RESULTS = PRIMARY / (
    "EEQI_min_max_program_area_weighted_primary_no_downstream_SpatialCV_results.csv"
)


# ------------------------------------------------------------
# Frozen cumulative-U1 authority
# ------------------------------------------------------------

HYDRO = CONTRACTS / "hydrology"

U1_PATH = WORK / "05_SPATIAL_CONTEXT" / "05_cumulative_upstream_U1.csv"

ANCESTOR_PAIRS = HYDRO / "cumulative_upstream_analysis" / "02_ancestor_focal_pairs.csv"


# ------------------------------------------------------------
# Historical locked formal result package
# Used ONLY as numerical authority / reproduction QA.
# ------------------------------------------------------------

# ============================================================
# 1. FORMAL MODEL CONTRACT
# ============================================================

Y = "EEQI_min_max"

LOCAL = [
    "Pat_ESS",
    "Pat_LSS",
    "Pat_PSS",
    "Pat_LanS",
    "Pro_SES",
    "Pro_EcoS",
    "Pro_EnvS",
]

NEIGHBOR = [f"{name}_lag_Q" for name in LOCAL]

UPSTREAM = [f"{name}_lag_U1" for name in LOCAL]

FULL_FEATURES = LOCAL + NEIGHBOR + UPSTREAM


EXPECTED_N = 187

EXPECTED_HEADWATERS = 97
EXPECTED_NONHEADWATERS = 90

EXPECTED_ROUNDS = {
    1: 327,
    2: 349,
    3: 367,
    4: 404,
    5: 352,
}

EXPECTED_FINAL_ROUNDS = 360


# ------------------------------------------------------------
# Numerical QA tolerances
# ------------------------------------------------------------

INPUT_TOL = 1e-10
RESULT_TOL = 1e-10
SHAP_ADDITIVITY_TOL = 1e-6


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require_paths(
    paths: Sequence[Path],
) -> None:

    missing = [str(path) for path in paths if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required authority/current inputs: " + "; ".join(missing)
        )


def write_csv(
    frame: pd.DataFrame,
    name: str,
) -> Path:

    path = OUT / name

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    return path


def pooled_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:

    y = np.asarray(
        list(y_true),
        dtype=float,
    )

    pred = np.asarray(
        list(y_pred),
        dtype=float,
    )

    residual = y - pred

    denominator = float(np.sum((y - y.mean()) ** 2))

    r2 = 1.0 - float(np.sum(residual**2)) / denominator if denominator > 0 else math.nan

    rmse = float(np.sqrt(np.mean(residual**2)))

    mae = float(np.mean(np.abs(residual)))

    pearson = (
        float(
            np.corrcoef(
                y,
                pred,
            )[0, 1]
        )
        if len(y) > 1
        else math.nan
    )

    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "Pearson_r": pearson,
    }


def describe(
    values: Iterable[float],
) -> dict[str, float | int]:

    clean = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).dropna()

    if clean.empty:
        return {
            key: (0 if key == "n" else math.nan)
            for key in [
                "n",
                "mean",
                "sd",
                "minimum",
                "Q1",
                "median",
                "Q3",
                "IQR",
                "P90",
                "maximum",
                "sum",
            ]
        }

    q1 = float(clean.quantile(0.25))

    q3 = float(clean.quantile(0.75))

    return {
        "n": int(clean.size),
        "mean": float(clean.mean()),
        "sd": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
        "minimum": float(clean.min()),
        "Q1": q1,
        "median": float(clean.median()),
        "Q3": q3,
        "IQR": q3 - q1,
        "P90": float(clean.quantile(0.90)),
        "maximum": float(clean.max()),
        "sum": float(clean.sum()),
    }


def share(
    numerator: np.ndarray | pd.Series,
    denominator: np.ndarray | pd.Series,
) -> np.ndarray:

    num = np.asarray(
        numerator,
        dtype=float,
    )

    den = np.asarray(
        denominator,
        dtype=float,
    )

    return np.divide(
        num,
        den,
        out=np.full_like(
            num,
            np.nan,
        ),
        where=(den > 0),
    )


# ============================================================
# 3. LOCKED XGBOOST CONTRACT
# ============================================================


def model_contract() -> tuple[
    dict,
    dict[int, int],
    int,
    dict[str, str],
]:

    raw = pd.read_csv(PARAMETERS)

    pmap = dict(
        zip(
            raw["parameter"].astype(str),
            raw["value"].astype(str),
        )
    )

    params = {
        "booster": pmap["booster"],
        "objective": pmap["objective"],
        "eta": float(pmap["eta"]),
        "max_depth": int(float(pmap["max_depth"])),
        "subsample": float(pmap["subsample"]),
        "colsample_bytree": float(pmap["colsample_bytree"]),
        "min_child_weight": float(pmap["min_child_weight"]),
    }

    cv = pd.read_csv(CV_RESULTS)

    rounds = {int(row.fold): int(row.best_nrounds) for row in cv.itertuples()}

    if rounds != EXPECTED_ROUNDS:
        raise ValueError(
            f"Frozen fold rounds changed: {rounds}; expected {EXPECTED_ROUNDS}"
        )

    final_rounds = int(float(pmap["final_nrounds"]))

    if final_rounds != EXPECTED_FINAL_ROUNDS:
        raise ValueError(
            "Frozen final_nrounds changed: "
            f"{final_rounds}; "
            "expected "
            f"{EXPECTED_FINAL_ROUNDS}"
        )

    return (
        params,
        rounds,
        final_rounds,
        pmap,
    )


# ============================================================
# 4. LOCKED FOLD-WISE IMPUTATION
# ============================================================


def fold_impute(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, float],
]:

    train2 = train.copy()

    test2 = test.copy()

    medians: dict[
        str,
        float,
    ] = {}

    for feature in features:
        median = float(train2[feature].median())

        if not np.isfinite(median):
            raise ValueError(f"Training-fold median unavailable for {feature}")

        if train2[feature].isna().any() or test2[feature].isna().any():
            train2[feature] = train2[feature].fillna(median)

            test2[feature] = test2[feature].fillna(median)

        medians[feature] = median

    return (
        train2,
        test2,
        medians,
    )


# ============================================================
# 5. LOCKED BOOSTER
# ============================================================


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

    settings = dict(params)

    settings["seed"] = int(seed)

    return xgb.train(
        settings,
        dmat,
        num_boost_round=int(rounds),
        verbose_eval=False,
    )


# ============================================================
# 6. OOF MODEL
# ============================================================


def fit_oof(
    data: pd.DataFrame,
    features: Sequence[str],
    model: str,
    rounds: dict[int, int],
    params: dict,
) -> tuple[
    dict,
    pd.DataFrame,
    pd.DataFrame,
]:

    prediction_rows: list[pd.DataFrame] = []
    median_rows: list[dict] = []
    for fold in range(
        1,
        6,
    ):
        train = data.loc[
            data["fold_id"] != fold,
            [
                "HydroID",
                Y,
                *features,
            ],
        ].copy()

        test = data.loc[
            data["fold_id"] == fold,
            [
                "HydroID",
                Y,
                *features,
            ],
        ].copy()

        (
            train2,
            test2,
            medians,
        ) = fold_impute(
            train,
            test,
            features,
        )

        booster = train_booster(
            train2[list(features)],
            train2[Y],
            rounds[fold],
            1000 + fold,
            params,
        )

        dtest = xgb.DMatrix(
            test2[list(features)].to_numpy(dtype=float),
            feature_names=list(features),
        )

        pred = booster.predict(dtest)

        prediction_rows.append(
            pd.DataFrame(
                {
                    "model": model,
                    "HydroID": test2["HydroID"].astype(int).to_numpy(),
                    "fold_id": fold,
                    "y_true": test2[Y].to_numpy(dtype=float),
                    "y_pred": pred.astype(float),
                    "residual": (test2[Y].to_numpy(dtype=float) - pred.astype(float)),
                    "frozen_seed": 1000 + fold,
                    "frozen_nrounds": rounds[fold],
                }
            )
        )

        median_rows.extend(
            {
                "model": model,
                "fold_id": fold,
                "feature": key,
                "training_fold_median": value,
            }
            for key, value in medians.items()
        )

    predictions = (
        pd.concat(
            prediction_rows,
            ignore_index=True,
        )
        .sort_values("HydroID")
        .reset_index(drop=True)
    )

    metrics = pooled_metrics(
        predictions["y_true"],
        predictions["y_pred"],
    )

    metrics.update(
        {
            "model": model,
            "n": int(len(predictions)),
            "feature_count": int(len(features)),
            "features": ";".join(features),
            "fold_assignment_reused": True,
            "parameters_reoptimized": False,
            "fold_rounds": ";".join(f"{key}:{rounds[key]}" for key in sorted(rounds)),
        }
    )

    return (
        metrics,
        predictions,
        pd.DataFrame(median_rows),
    )


# ============================================================
# 7. FINAL MODEL + TREESHAP
# ============================================================


def fit_final_model(
    data: pd.DataFrame,
    params: dict,
    final_rounds: int,
    *,
    archived_booster: Path | None = None,
) -> tuple[
    xgb.Booster,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    float,
]:

    complete = data[
        [
            "HydroID",
            Y,
            *FULL_FEATURES,
        ]
    ].copy()

    median_rows = []

    for feature in FULL_FEATURES:
        median = float(complete[feature].median())

        complete[feature] = complete[feature].fillna(median)

        median_rows.append(
            {
                "feature": feature,
                "training_full_median": median,
            }
        )

    if archived_booster is None:
        booster = train_booster(
            complete[FULL_FEATURES], complete[Y], final_rounds, 123, params
        )
    else:
        booster = xgb.Booster(model_file=archived_booster)
        if (
            booster.feature_names != list(FULL_FEATURES)
            or booster.num_boosted_rounds() != final_rounds
        ):
            raise ValueError(
                "Archived booster feature order or round count does not match the contract."
            )

    dmat = xgb.DMatrix(
        complete[FULL_FEATURES].to_numpy(dtype=float),
        feature_names=FULL_FEATURES,
    )

    contributions = booster.predict(
        dmat,
        pred_contribs=True,
    )

    if contributions.shape != (
        187,
        22,
    ):
        raise ValueError(f"Unexpected TreeSHAP shape: {contributions.shape}")

    predictions = booster.predict(dmat)

    additivity_error = float(np.max(np.abs(contributions.sum(axis=1) - predictions)))

    shap_values = pd.DataFrame(
        contributions[:, :-1],
        columns=FULL_FEATURES,
    )

    shap_wide = pd.concat(
        [
            complete[["HydroID"]].reset_index(drop=True),
            shap_values.add_prefix("SHAP_"),
        ],
        axis=1,
    )

    feature_context = dict(
        zip(
            FULL_FEATURES,
            (["local"] * 7 + ["neighboring"] * 7 + ["upstream"] * 7),
        )
    )

    long_rows = []

    for feature in FULL_FEATURES:
        long_rows.append(
            pd.DataFrame(
                {
                    "HydroID": complete["HydroID"].astype(int).to_numpy(),
                    "feature": feature,
                    "shap_value": shap_values[feature].to_numpy(dtype=float),
                    "feature_value": complete[feature].to_numpy(dtype=float),
                    "spatial_context": feature_context[feature],
                }
            )
        )

    shap_long = (
        pd.concat(
            long_rows,
            ignore_index=True,
        )
        .sort_values(
            [
                "HydroID",
                "feature",
            ]
        )
        .reset_index(drop=True)
    )

    return (
        booster,
        complete,
        pd.DataFrame(median_rows),
        shap_wide,
        shap_long,
        additivity_error,
    )


# ============================================================
# 8. SHAP SPATIAL-ORIGIN OUTPUTS
# ============================================================


def shap_origin_outputs(
    data: pd.DataFrame,
    shap_long: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    work = shap_long.copy()

    work["abs_shap"] = work["shap_value"].abs()

    origin = work.pivot_table(
        index="HydroID",
        columns="spatial_context",
        values="abs_shap",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    origin = origin.rename(
        columns={
            "local": "local_abs_shap",
            "neighboring": "neighborhood_abs_shap",
            "upstream": "upstream_abs_shap",
        }
    )

    origin = data[
        [
            "HydroID",
            "n_upstream_ancestors",
        ]
    ].merge(
        origin,
        on="HydroID",
        how="left",
        validate="one_to_one",
    )

    origin["is_headwater"] = origin["n_upstream_ancestors"].eq(0)

    origin["cross_boundary_abs_shap"] = (
        origin["neighborhood_abs_shap"] + origin["upstream_abs_shap"]
    )

    origin["total_abs_shap"] = (
        origin["local_abs_shap"] + origin["cross_boundary_abs_shap"]
    )

    origin["local_abs_share"] = share(
        origin["local_abs_shap"],
        origin["total_abs_shap"],
    )

    origin["neighborhood_abs_share"] = share(
        origin["neighborhood_abs_shap"],
        origin["total_abs_shap"],
    )

    origin["upstream_abs_share"] = share(
        origin["upstream_abs_shap"],
        origin["total_abs_shap"],
    )

    origin["cross_boundary_abs_share"] = share(
        origin["cross_boundary_abs_shap"],
        origin["total_abs_shap"],
    )

    origin["upstream_share_of_cross_boundary_abs"] = share(
        origin["upstream_abs_shap"],
        origin["cross_boundary_abs_shap"],
    )

    means = {
        key: float(origin[key].mean())
        for key in [
            "local_abs_shap",
            "neighborhood_abs_shap",
            "upstream_abs_shap",
        ]
    }

    total_mean = sum(means.values())

    summary = pd.DataFrame(
        [
            {
                "scope": "Full 187",
                "spatial_origin": "Local",
                "mean_sum_abs_SHAP": means["local_abs_shap"],
                "mean_abs_SHAP_share": (means["local_abs_shap"] / total_mean),
            },
            {
                "scope": "Full 187",
                "spatial_origin": "Neighborhood",
                "mean_sum_abs_SHAP": means["neighborhood_abs_shap"],
                "mean_abs_SHAP_share": (means["neighborhood_abs_shap"] / total_mean),
            },
            {
                "scope": "Full 187",
                "spatial_origin": "Upstream",
                "mean_sum_abs_SHAP": means["upstream_abs_shap"],
                "mean_abs_SHAP_share": (means["upstream_abs_shap"] / total_mean),
            },
        ]
    )

    distributions = []

    for scope, subset in [
        (
            "Full 187",
            origin,
        ),
        (
            "Non-headwater 90",
            origin.loc[~origin["is_headwater"]],
        ),
    ]:
        for metric in [
            "cross_boundary_abs_share",
            "cross_boundary_abs_shap",
            "upstream_share_of_cross_boundary_abs",
        ]:
            distributions.append(
                {
                    "scope": scope,
                    "metric": metric,
                    **describe(subset[metric]),
                }
            )

    return (
        origin,
        summary,
        pd.DataFrame(distributions),
    )


# ============================================================
# 9. FEATURE LIST
# ============================================================


def make_feature_list() -> pd.DataFrame:

    rows = []

    for order, feature in enumerate(
        FULL_FEATURES,
        start=1,
    ):
        if feature in LOCAL:
            context = "local"

            if feature.startswith("Pat_"):
                program = "Landscape pattern"

            elif feature == "Pro_SES":
                program = "Social-economic process"

            elif feature == "Pro_EcoS":
                program = "Ecological process"

            else:
                program = "Environmental process"

        elif feature in NEIGHBOR:
            context = "neighboring"

            program = "Cross-boundary context"

        else:
            context = "upstream"

            program = "Cross-boundary context"

        rows.append(
            {
                "predictor_order": order,
                "feature": feature,
                "spatial_context": context,
                "program": program,
                "included_in_management_interpretation": True,
                "upstream_representation": (
                    "cumulative_incremental_area_weighted"
                    if context == "upstream"
                    else "not_applicable"
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. CURRENT INPUT ASSEMBLY
# ============================================================


def load_current_inputs() -> tuple[
    pd.DataFrame,
    dict,
    dict[int, int],
    int,
    dict[str, str],
]:

    require_paths(
        [
            CURRENT_21P,
            FOLDS,
            PARAMETERS,
            CV_RESULTS,
            U1_PATH,
            ANCESTOR_PAIRS,
        ]
    )

    current = pd.read_csv(CURRENT_21P)

    folds = pd.read_csv(FOLDS)

    u1 = pd.read_csv(U1_PATH)

    required_current = [
        "HydroID",
        Y,
        *FULL_FEATURES,
    ]

    missing = [col for col in required_current if col not in current.columns]

    if missing:
        raise ValueError(f"Current 21P input missing columns: {missing}")

    required_u1_meta = [
        "HydroID",
        "n_upstream_ancestors",
        "total_upstream_incremental_area_km2",
        "structural_upstream_NA",
    ]

    missing = [col for col in required_u1_meta if col not in u1.columns]

    if missing:
        raise ValueError(f"Frozen U1 table missing metadata columns: {missing}")

    for frame in [
        current,
        folds,
        u1,
    ]:
        frame["HydroID"] = pd.to_numeric(
            frame["HydroID"],
            errors="raise",
        ).astype(int)

    for label, frame in [
        (
            "Current 21P",
            current,
        ),
        (
            "Frozen folds",
            folds,
        ),
        (
            "Frozen U1",
            u1,
        ),
    ]:
        if len(frame) != EXPECTED_N or frame["HydroID"].nunique() != EXPECTED_N:
            raise ValueError(f"{label} must contain 187 unique HydroIDs")

    fold_extra = [col for col in folds.columns if col != "HydroID"]

    data = (
        current[
            [
                "HydroID",
                Y,
                *LOCAL,
                *NEIGHBOR,
                *UPSTREAM,
            ]
        ]
        .merge(
            u1[required_u1_meta],
            on="HydroID",
            how="left",
            validate="one_to_one",
        )
        .merge(
            folds,
            on="HydroID",
            how="left",
            validate="one_to_one",
        )
    )

    original_order = [
        "HydroID",
        Y,
        *LOCAL,
        *NEIGHBOR,
        "n_upstream_ancestors",
        "total_upstream_incremental_area_km2",
        "structural_upstream_NA",
        *UPSTREAM,
        *fold_extra,
    ]

    data = data[original_order]

    if data["fold_id"].isna().any():
        raise ValueError("Fold join produced missing assignments")

    data["fold_id"] = data["fold_id"].astype(int)

    (
        params,
        rounds,
        final_rounds,
        pmap,
    ) = model_contract()

    return (
        data.sort_values("HydroID").reset_index(drop=True),
        params,
        rounds,
        final_rounds,
        pmap,
    )


# ============================================================
# 11. U1 AUTHORITY QA
# ============================================================


def validate_u1(
    data: pd.DataFrame,
) -> dict[
    str,
    float | int | bool,
]:

    pairs = pd.read_csv(ANCESTOR_PAIRS)

    for column in [
        "focal_HydroID",
        "upstream_HydroID",
    ]:
        pairs[column] = pd.to_numeric(
            pairs[column],
            errors="raise",
        ).astype(int)

    if pairs.duplicated(
        [
            "focal_HydroID",
            "upstream_HydroID",
        ]
    ).any():
        raise ValueError(
            "An ancestor is counted more than once for at least one focal subwatershed"
        )

    if (pairs["focal_HydroID"] == pairs["upstream_HydroID"]).any():
        raise ValueError("Focal subwatershed appears among its own upstream ancestors")

    local = data[
        [
            "HydroID",
            *LOCAL,
        ]
    ].rename(columns={"HydroID": "upstream_HydroID"})

    work = pairs.merge(
        local,
        on="upstream_HydroID",
        how="left",
        validate="many_to_one",
    )

    reconstructed_rows = []

    for focal, group in work.groupby(
        "focal_HydroID",
        sort=True,
    ):
        weights = group["incremental_area_km2"].to_numpy(dtype=float)

        row = {"HydroID": int(focal)}

        for (
            local_name,
            upstream_name,
        ) in zip(
            LOCAL,
            UPSTREAM,
        ):
            row[upstream_name] = float(
                np.average(
                    group[local_name].to_numpy(dtype=float),
                    weights=weights,
                )
            )

        reconstructed_rows.append(row)

    reconstructed = pd.DataFrame(reconstructed_rows)

    check = data[
        [
            "HydroID",
            *UPSTREAM,
        ]
    ].merge(
        reconstructed,
        on="HydroID",
        how="left",
        suffixes=(
            "_saved",
            "_reconstructed",
        ),
    )

    errors = []

    for feature in UPSTREAM:
        valid = (
            check[f"{feature}_saved"].notna()
            | check[f"{feature}_reconstructed"].notna()
        )

        errors.extend(
            np.abs(
                check.loc[
                    valid,
                    f"{feature}_saved",
                ]
                - check.loc[
                    valid,
                    f"{feature}_reconstructed",
                ]
            )
            .dropna()
            .tolist()
        )

    max_error = float(max(errors)) if errors else 0.0

    headwater = data["n_upstream_ancestors"].eq(0)

    return {
        "ancestor_focal_pairs": int(len(pairs)),
        "duplicate_ancestor_focal_pairs": int(
            pairs.duplicated(
                [
                    "focal_HydroID",
                    "upstream_HydroID",
                ]
            ).sum()
        ),
        "focal_included_as_ancestor": int(
            (pairs["focal_HydroID"] == pairs["upstream_HydroID"]).sum()
        ),
        "headwater_n": int(headwater.sum()),
        "nonheadwater_n": int((~headwater).sum()),
        "headwater_U1_missing_cells": int(
            data.loc[
                headwater,
                UPSTREAM,
            ]
            .isna()
            .sum()
            .sum()
        ),
        "nonheadwater_U1_missing_cells": int(
            data.loc[
                ~headwater,
                UPSTREAM,
            ]
            .isna()
            .sum()
            .sum()
        ),
        "U1_reconstruction_max_abs_error": max_error,
        "weight_field": "incremental_area_km2",
        "cumulative_drainage_area_used_as_weight": False,
    }


# ============================================================
# 12. NUMERICAL AUTHORITY PARITY
# ============================================================


def main() -> None:

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Runtime must match locked XGBoost authority
    # --------------------------------------------------------

    if xgb.__version__ != "3.3.0":
        raise RuntimeError("Python xgboost 3.3.0 required")

    # --------------------------------------------------------
    # Assemble current model input
    # --------------------------------------------------------

    (
        data,
        params,
        rounds,
        final_rounds,
        pmap,
    ) = load_current_inputs()

    # ========================================================
    # A. U1 FORMAL QA
    # ========================================================

    u1_validation = validate_u1(data)

    if (
        u1_validation["headwater_n"] != EXPECTED_HEADWATERS
        or u1_validation["nonheadwater_n"] != EXPECTED_NONHEADWATERS
    ):
        raise ValueError("Headwater/non-headwater counts changed")

    if u1_validation["headwater_U1_missing_cells"] != EXPECTED_HEADWATERS * len(
        UPSTREAM
    ):
        raise ValueError("Headwater U1 structural NA gate failed")

    if u1_validation["nonheadwater_U1_missing_cells"] != 0:
        raise ValueError("Non-headwater U1 completeness gate failed")

    if float(u1_validation["U1_reconstruction_max_abs_error"]) > 1e-12:
        raise ValueError("Cumulative U1 reconstruction gate failed")

    # ========================================================
    # B. CURRENT 21P vs LOCKED FORMAL MATRIX
    # ========================================================

    write_csv(data, "01_formal_model_matrix_raw.csv")

    feature_list = make_feature_list()

    write_csv(
        feature_list,
        "02_formal_feature_list.csv",
    )

    # ========================================================
    # C. FULL 187 FROZEN-FOLD OOF
    # ========================================================

    (
        full_metrics,
        full_predictions,
        full_fold_medians,
    ) = fit_oof(
        data,
        FULL_FEATURES,
        "LNU_full187",
        rounds,
        params,
    )

    full_perf = pd.DataFrame([full_metrics])

    write_csv(
        full_perf,
        "03_full187_spatial_OOF_performance.csv",
    )

    write_csv(
        full_predictions,
        "04_full187_spatial_OOF_predictions.csv",
    )

    write_csv(
        full_fold_medians,
        "05_full187_fold_medians.csv",
    )

    # ========================================================
    # D. FINAL 360-ROUND MODEL + TREESHAP
    # ========================================================

    (
        booster,
        complete,
        full_medians,
        shap_wide,
        shap_long,
        additivity_error,
    ) = fit_final_model(
        data,
        params,
        final_rounds,
    )

    booster.save_model(OUT / "formal_cumulative_upstream_model.ubj")

    write_csv(
        complete,
        "06_full_model_matrix_imputed.csv",
    )

    write_csv(
        full_medians,
        "07_full_model_medians.csv",
    )

    write_csv(
        shap_wide,
        "08_formal_SHAP_wide.csv",
    )

    write_csv(
        shap_long,
        "09_formal_SHAP_long.csv",
    )

    (
        origin_detail,
        origin_summary,
        origin_distribution,
    ) = shap_origin_outputs(
        data,
        shap_long,
    )

    write_csv(
        origin_detail,
        "10_SHAP_spatial_origin_by_HydroID.csv",
    )

    write_csv(
        origin_summary,
        "11_SHAP_spatial_origin_summary.csv",
    )

    write_csv(
        origin_distribution,
        "12_crossboundary_absolute_SHAP_distribution.csv",
    )

    # ========================================================
    # E. NON-HEADWATER n=90 SIX PREDICTOR SETS
    # ========================================================

    nonhead = data.loc[data["n_upstream_ancestors"] > 0].copy()

    if len(nonhead) != EXPECTED_NONHEADWATERS:
        raise ValueError(f"Non-headwater n={len(nonhead)}; expected 90")

    configs = {
        "L": LOCAL,
        "N": NEIGHBOR,
        "U": UPSTREAM,
        "LN": LOCAL + NEIGHBOR,
        "LU": LOCAL + UPSTREAM,
        "LNU": FULL_FEATURES,
    }

    nonhead_metrics = []
    nonhead_predictions = []
    nonhead_medians = []

    for model, features in configs.items():
        (
            metrics,
            predictions,
            medians,
        ) = fit_oof(
            nonhead,
            features,
            model,
            rounds,
            params,
        )

        nonhead_metrics.append(metrics)

        nonhead_predictions.append(predictions)

        nonhead_medians.append(medians)

    nonhead_perf = pd.DataFrame(nonhead_metrics)

    nonhead_predictions_df = pd.concat(
        nonhead_predictions,
        ignore_index=True,
    )

    nonhead_medians_df = pd.concat(
        nonhead_medians,
        ignore_index=True,
    )

    write_csv(
        nonhead_perf,
        "13_nonheadwater_predictor_set_performance.csv",
    )

    write_csv(
        nonhead_predictions_df,
        "14_nonheadwater_OOF_predictions.csv",
    )

    write_csv(
        nonhead_medians_df,
        "15_nonheadwater_fold_medians.csv",
    )

    perf_index = nonhead_perf.set_index("model")

    deltas = pd.DataFrame(
        [
            {
                "comparison": "LU-L",
                "delta_R2": float(
                    perf_index.loc[
                        "LU",
                        "R2",
                    ]
                    - perf_index.loc[
                        "L",
                        "R2",
                    ]
                ),
            },
            {
                "comparison": "LNU-LN",
                "delta_R2": float(
                    perf_index.loc[
                        "LNU",
                        "R2",
                    ]
                    - perf_index.loc[
                        "LN",
                        "R2",
                    ]
                ),
            },
        ]
    )

    write_csv(
        deltas,
        "16_nonheadwater_delta_performance.csv",
    )

    # ========================================================
    # F. LOCKED OUTPUT PARITY QA
    # ========================================================

    if additivity_error > SHAP_ADDITIVITY_TOL:
        raise RuntimeError("SHAP additivity failed")
    (OUT / "17_recompute_QA.json").write_text(json.dumps({
        "runtime": {"python":sys.version.split()[0], "xgboost":xgb.__version__, "numpy":np.__version__, "pandas":pd.__version__},
        "u1_validation":u1_validation, "shap_additivity_max_abs_error":float(additivity_error),
        "fold_rounds":rounds, "final_rounds":final_rounds}, indent=2))
    print(full_perf.to_string(index=False))
    print(origin_summary.to_string(index=False))

if __name__ == "__main__":
    main()
