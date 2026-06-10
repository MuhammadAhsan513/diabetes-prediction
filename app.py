"""
Diabetes Prediction API
-----------------------
Author  : Your Name
Version : 2.0.0
Stack   : FastAPI · Pydantic v2 · scikit-learn · joblib
"""

from __future__ import annotations

import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("diabetes_api")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_model.pkl"
COLUMNS_PATH = BASE_DIR / "training_columns.pkl"

LABEL_MAP: dict[str, str] = {
    "N": "Non-Diabetic",
    "Y": "Diabetic",
    "P": "Pre-Diabetic",
}

VALID_GENDERS = {"M", "F"}

# ──────────────────────────────────────────────────────────────────────────────
# Application State  (shared across requests, loaded once at startup)
# ──────────────────────────────────────────────────────────────────────────────
class AppState:
    model: Any = None
    training_columns: list[str] = []


state = AppState()


# ──────────────────────────────────────────────────────────────────────────────
# Lifespan  (replaces deprecated @app.on_event)
# ──────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML artefacts once at startup; release on shutdown."""
    # ── Startup ──
    logger.info("Loading ML artefacts …")

    if not MODEL_PATH.exists():
        logger.critical("diabetes_model.pkl not found at %s", MODEL_PATH)
        raise RuntimeError(f"Model file missing: {MODEL_PATH}")

    if not COLUMNS_PATH.exists():
        logger.critical("training_columns.pkl not found at %s", COLUMNS_PATH)
        raise RuntimeError(f"Columns file missing: {COLUMNS_PATH}")

    try:
     state.model = joblib.load(MODEL_PATH)
     state.training_columns = list(joblib.load(COLUMNS_PATH))  # list() handles any type
     logger.info("✅ Model loaded  →  %s", MODEL_PATH.name)
     logger.info("✅ Columns loaded →  %s", state.training_columns)
    except Exception as exc:
     logger.critical("Failed to load artefacts: %s", exc, exc_info=True)
     raise RuntimeError("Artefact loading failed") from exc
    yield  # ── application runs here ──

    # ── Shutdown ──
    logger.info("Shutting down — releasing resources.")
    state.model = None
    state.training_columns = []


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Diabetes Prediction API",
    description=(
        "Predict whether a patient is **Diabetic**, **Non-Diabetic**, or "
        "**Pre-Diabetic** from clinical blood-work features."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ──────────────────────────────────────────────────────────────────────────────
# Custom Exception Handlers
# ──────────────────────────────────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clean 422 with field-level error details."""
    errors = [
        {
            "field": " → ".join(str(loc) for loc in err["loc"]),
            "message": err["msg"],
            "invalid_value": err.get("input"),
        }
        for err in exc.errors()
    ]
    logger.warning("Validation error on %s: %s", request.url.path, errors)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"status": "error", "detail": "Input validation failed", "errors": errors},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    """Uniform JSON shape for every HTTP error."""
    logger.warning("HTTP %s on %s — %s", exc.status_code, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "detail": exc.detail},
    )


# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────
class PatientData(BaseModel):
    """Clinical input features for a single patient."""

    age:    float = Field(..., gt=0,  le=120, description="Age in years")
    urea:   float = Field(..., ge=0,          description="Blood urea (mmol/L)")
    cr:     float = Field(..., ge=0,          description="Creatinine (μmol/L)")
    hba1c:  float = Field(..., ge=0,  le=20,  description="HbA1c (%)")
    chol:   float = Field(..., ge=0,          description="Total cholesterol (mmol/L)")
    tg:     float = Field(..., ge=0,          description="Triglycerides (mmol/L)")
    hdl:    float = Field(..., ge=0,          description="HDL cholesterol (mmol/L)")
    ldl:    float = Field(..., ge=0,          description="LDL cholesterol (mmol/L)")
    vldl:   float = Field(..., ge=0,          description="VLDL cholesterol (mmol/L)")
    bmi:    float = Field(..., gt=0,  le=80,  description="Body Mass Index (kg/m²)")
    gender: str   = Field(...,                description="Patient gender: 'M' or 'F'")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        normalised = v.strip().upper()
        if normalised not in VALID_GENDERS:
            raise ValueError(f"gender must be one of {sorted(VALID_GENDERS)}, got '{v}'")
        return normalised

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "Diabetic patient",
                    "value": {
                        "age": 65, "urea": 7.5, "cr": 52.0, "hba1c": 11.2,
                        "chol": 6.1, "tg": 2.8, "hdl": 0.9, "ldl": 3.5,
                        "vldl": 1.2, "bmi": 32.5, "gender": "M",
                    },
                },
                {
                    "summary": "Non-diabetic patient",
                    "value": {
                        "age": 28, "urea": 4.2, "cr": 48.0, "hba1c": 5.1,
                        "chol": 4.0, "tg": 1.2, "hdl": 1.8, "ldl": 2.1,
                        "vldl": 0.6, "bmi": 22.0, "gender": "F",
                    },
                },
            ]
        }
    }


class PredictionResponse(BaseModel):
    status:           str = Field(..., description="'success' or 'error'")
    prediction_code:  str = Field(..., description="Raw model output ('Y' / 'N' / 'P')")
    prediction_label: str = Field(..., description="Human-readable diagnosis")


class HealthResponse(BaseModel):
    status:  str = Field(..., description="API liveness")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Whether the ML model is ready")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _build_feature_frame(data: PatientData) -> pd.DataFrame:
    """
    Map Pydantic fields → exact column names expected by the trained model.
    Gender is manually one-hot encoded (Gender_M=1/0; no Gender_F column
    because it was dropped as the baseline during training).
    """
    row = {
        "AGE":      data.age,
        "Urea":     data.urea,
        "Cr":       data.cr,
        "HbA1c":    data.hba1c,
        "Chol":     data.chol,
        "TG":       data.tg,
        "HDL":      data.hdl,
        "LDL":      data.ldl,
        "VLDL":     data.vldl,
        "BMI":      data.bmi,
        "Gender_M": 1 if data.gender == "M" else 0,
    }
    df = pd.DataFrame([row])
    # Align with training columns — fills any unseen columns with 0
    df = df.reindex(columns=state.training_columns, fill_value=0)
    return df


def _assert_model_ready() -> None:
    """Raise 503 if the model was not loaded successfully at startup."""
    if state.model is None or not state.training_columns:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model is not available. Please try again later.",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────
@app.get(
    "/",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Monitoring"],
)
def health_check() -> HealthResponse:
    """Liveness probe — confirms the API is running and the model is loaded."""
    return HealthResponse(
        status="API is running",
        version=app.version,
        model_loaded=state.model is not None,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict diabetes",
    tags=["Prediction"],
    responses={
        422: {"description": "Input validation failed"},
        503: {"description": "Model not available"},
        500: {"description": "Internal prediction error"},
    },
)
def predict(data: PatientData) -> PredictionResponse:
    """
    Accepts patient clinical data and returns a diabetes prediction.

    - **Y** → Diabetic  
    - **N** → Non-Diabetic  
    - **P** → Pre-Diabetic
    """
    _assert_model_ready()

    try:
        df = _build_feature_frame(data)
        logger.info("Predicting for input: %s", data.model_dump())

        raw: np.ndarray = state.model.predict(df)
        code = str(raw[0]).strip()  # model returns strings like 'Y', 'N ', 'P'
        label = LABEL_MAP.get(code, "Unknown")

        logger.info("Prediction → code=%s  label=%s", code, label)
        return PredictionResponse(
            status="success",
            prediction_code=code,
            prediction_label=label,
        )

    except HTTPException:
        raise  # re-raise our own controlled errors

    except Exception as exc:
        logger.error("Unexpected prediction error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during prediction.",
        ) from exc


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )