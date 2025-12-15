from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Literal, Union, Any
from pathlib import Path
import os
import pandas as pd
import joblib
import logging
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Try optional xgboost import (only needed for JSON Booster models)
try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover
    xgb = None

# Configure logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("smartscape")

app = FastAPI(title="SmartScape API", version="0.1.4")

# Enable permissive CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths to model and data (relative to backend/)
BASE_DIR = Path(__file__).resolve().parent.parent  # points to backend/
PROJECT_ROOT = BASE_DIR.parent  # project root with html, css, js, assets
MODEL_PATH = BASE_DIR / "xgb_model.pkl"
DATA_PATH = BASE_DIR / "riskdata_v2.csv"

# Hold loaded assets
app.state.model = None
app.state.data = None
app.state.model_path = None

# Optional models kept for compatibility (not used by endpoint)
class PointRegion(BaseModel):
    type: Literal["Point"]
    coordinates: List[float]

class PolygonRegion(BaseModel):
    type: Literal["Polygon"]
    coordinates: List[List[float]]

class AnalyzeRegionLoose(BaseModel):
    region: Any

# ----------------- Helpers -----------------

def _detect_lat_lon_columns(df: pd.DataFrame):
    lower_map = {c.lower(): c for c in df.columns}
    candidates = [("latitude", "longitude"), ("lat", "lng"), ("lat", "lon"), ("y", "x")]
    for la, lo in candidates:
        if la in lower_map and lo in lower_map:
            return lower_map[la], lower_map[lo]
    return None, None


def _build_feature_frame(row: pd.Series, lat_col: str = None, lon_col: str = None) -> pd.DataFrame:
    df_row = row.to_frame().T
    feats = df_row.select_dtypes(include=["number"]).copy()
    drop_names = {"label", "target", "class", "risk", "hazard", "hazard_prob", "hazard_label"}
    if lat_col:
        drop_names.add(lat_col)
    if lon_col:
        drop_names.add(lon_col)
    drop_lower = {str(n).lower() for n in drop_names}
    cols_to_drop = [c for c in feats.columns if c.lower() in drop_lower]
    feats = feats.drop(columns=cols_to_drop, errors="ignore")
    if feats.shape[1] == 0:
        feats = pd.DataFrame({"_bias": [0.0]})
    return feats


def _find_model_path() -> Path | None:
    env_path = os.getenv("MODEL_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    for p in [
        BASE_DIR / "finalmodel.pkl",
        BASE_DIR / "xgb_model.pkl",
        BASE_DIR / "finalmodel.joblib",
        BASE_DIR / "model.joblib",
        BASE_DIR / "finalmodel.json",
        BASE_DIR / "model.json",
    ]:
        if p.exists():
            return p
    if (BASE_DIR / "finalmodel.json").exists():
        return BASE_DIR / "finalmodel.json"
    return None

# New helper: get expected feature names from model if available
def _get_expected_feature_names(model) -> list | None:
    try:
        # XGBClassifier exposes booster with feature names
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            names = getattr(booster, "feature_names", None)
            if names:
                return list(names)
    except Exception:
        pass
    try:
        # scikit-learn compatible API
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
    except Exception:
        pass
    return None

# Align columns to expected feature names: drop extras, add missing as 0.0, order columns
def _align_features_to_model(feats: pd.DataFrame, model) -> pd.DataFrame:
    expected = _get_expected_feature_names(model)
    if not expected:
        return feats
    # Drop extras
    keep_set = set(expected)
    feats_aligned = feats.loc[:, [c for c in feats.columns if c in keep_set]].copy()
    # Add missing
    for name in expected:
        if name not in feats_aligned.columns:
            feats_aligned[name] = 0.0
    # Ensure order
    feats_aligned = feats_aligned[expected]
    return feats_aligned

@app.on_event("startup")
def load_assets():
    model_path = _find_model_path()
    app.state.model_path = str(model_path) if model_path else None
    if model_path is None:
        logger.warning("[startup] No model file found in backend/. Set MODEL_PATH or place a model file.")
    else:
        logger.info("[startup] Model file resolved: %s", model_path)

    app.state.model = None
    if model_path is not None:
        try:
            suffix = model_path.suffix.lower()
            if suffix in (".pkl", ".joblib"):
                logger.info("[startup] Loading pickle/joblib model: %s", model_path.name)
                app.state.model = joblib.load(model_path)
            elif suffix == ".json" and xgb is not None:
                logger.info("[startup] Loading XGBoost JSON Booster: %s", model_path.name)
                booster = xgb.Booster()
                booster.load_model(str(model_path))
                app.state.model = booster
            if app.state.model is not None:
                logger.info("[startup] Model loaded successfully: type=%s", type(app.state.model).__name__)
        except Exception:
            logger.exception("[startup] Failed to load model at %s", model_path)
            app.state.model = None

    try:
        if DATA_PATH.exists():
            logger.info("[startup] Loading data CSV: %s", DATA_PATH)
            df = pd.read_csv(DATA_PATH)
            app.state.data = df
            logger.info("[startup] Data loaded: rows=%d, cols=%d", df.shape[0], df.shape[1])
        else:
            logger.warning("[startup] Data file not found at %s", DATA_PATH)
            app.state.data = None
    except Exception:
        logger.exception("[startup] Failed to load data at %s", DATA_PATH)
        app.state.data = None

@app.get("/health")
def health():
    model_loaded = app.state.model is not None
    data_rows = int(app.state.data.shape[0]) if app.state.data is not None else 0
    return {"status": "ok", "model_loaded": model_loaded, "data_rows": data_rows, "model_path": app.state.model_path}

# Always predict using a random record; ignore request body.
@app.post("/api/analyze-region")
@app.get("/api/analyze-region")
def analyze_region():
    df = app.state.data
    model = app.state.model

    used_idx = None
    feats = pd.DataFrame({"_bias": [0.0]})
    prediction = None

    try:
        if df is not None and len(df) > 0:
            sample_row = df.sample(n=1).iloc[0]
            used_idx = int(sample_row.name) if sample_row.name is not None else None
            lat_col, lon_col = _detect_lat_lon_columns(df)
            feats = _build_feature_frame(sample_row, lat_col, lon_col)
            # Align to model's expected features to avoid mismatch
            if model is not None:
                feats = _align_features_to_model(feats, model)
                if xgb is not None and isinstance(model, xgb.Booster):
                    dmatrix = xgb.DMatrix(feats)
                    pred = model.predict(dmatrix)
                    prediction = float(pred[0]) if len(pred) > 0 else None
                else:
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(feats)
                        if proba is not None and getattr(proba, "ndim", 0) == 2 and proba.shape[1] > 1:
                            prediction = float(proba[0, 1])
                        else:
                            prediction = float(proba[0]) if proba is not None else None
                    elif hasattr(model, "predict"):
                        yhat = model.predict(feats)
                        prediction = float(yhat[0]) if yhat is not None else None
    except Exception:
        logger.exception("[analyze] Failed to compute prediction")
        prediction = None

    return {
        "status": "ok",
        "used_row_index": used_idx,
        "features_used": list(feats.columns),
        "prediction": prediction,
    }

# Serve the frontend from the same origin to avoid CORS
app.mount("/ui", StaticFiles(directory=str(PROJECT_ROOT), html=True), name="ui")

