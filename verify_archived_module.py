"""Verify TreeSHAP from the archived final module model; no training or writes."""
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "results/07_MODEL_RESULTS/module_model_formal_U1"
TOL = 1e-6


def main():
    model = xgb.Booster()
    model.load_model(str(MODEL_DIR / "formal_cumulative_upstream_model.ubj"))
    data = pd.read_csv(MODEL_DIR / "06_full_model_matrix_imputed.csv").set_index("HydroID")
    reference = pd.read_csv(MODEL_DIR / "08_formal_SHAP_wide.csv").set_index("HydroID")
    features = model.feature_names
    if not features or len(features) != 21 or len(set(features)) != 21:
        raise ValueError("Expected 21 unique archived model features.")
    if len(data) != 187 or len(reference) != 187 or not data.index.is_unique or not reference.index.is_unique:
        raise ValueError("Expected 187 unique HydroID records in each table.")
    if set(data.index) != set(reference.index):
        raise ValueError("HydroID coverage differs.")
    X = data[features].to_numpy(dtype=float)
    expected = reference.loc[data.index, ["SHAP_" + f for f in features]].to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(expected).all():
        raise ValueError("Nonfinite predictor or reference SHAP value.")
    dm = xgb.DMatrix(X, feature_names=features)
    contributions = model.predict(dm, pred_contribs=True)
    if contributions.shape != (187, 22) or not np.isfinite(contributions).all():
        raise ValueError("Unexpected SHAP output.")
    shap = contributions[:, :-1]
    difference = np.abs(shap - expected)
    print("SHAP matrix:", shap.shape)
    print("Max absolute difference:", float(difference.max()))
    print("Mean absolute difference:", float(difference.mean()))
    if difference.max() > TOL:
        raise SystemExit("REVIEW REQUIRED: archived model SHAP parity exceeds 1e-6.")
    print("PASS: Archived model reproduces final SHAP results.")


if __name__ == "__main__":
    main()
