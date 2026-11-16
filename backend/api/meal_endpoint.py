"""
backend/api/meal_endpoint.py

FastAPI application entry point for the Aeterna meal analysis API.

Mobile integration notes
------------------------
Android emulator traffic arrives from 10.0.2.2 (host loopback alias).
Physical device traffic arrives from your LAN subnet.
The CORS configuration below allows both, plus localhost for browser testing.

To run standalone (outside Docker):
    uvicorn backend.api.meal_endpoint:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys
import os
import tempfile
import math
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------------------------------------------
# Path bootstrap — allow imports from project root when running without install
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from shared.schemas.meal import MealAnalysisResponse, NutritionBreakdown

# ---------------------------------------------------------------------------
# App instantiation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Aeterna API",
    description="AI-driven nutritional and metabolic tracking backend.",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# CORS — mobile client configuration
# ---------------------------------------------------------------------------
# Android emulator routes host traffic through 10.0.2.2.
# Physical devices on the same LAN use the host machine''s IP directly.
# Adjust ALLOWED_ORIGINS via environment variable for staging/production.
_DEFAULT_ORIGINS = [
    "http://10.0.2.2:8000",   # Android emulator → host loopback
    "http://10.0.2.2",
    "http://localhost:8000",   # Browser / web dev
    "http://localhost:3000",
    "http://127.0.0.1:8000",
]

ALLOWED_ORIGINS: list[str] = (
    os.environ.get("CORS_ORIGINS", "").split(",")
    if os.environ.get("CORS_ORIGINS")
    else _DEFAULT_ORIGINS
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Placeholder ML stubs (replace with real model calls)
# ---------------------------------------------------------------------------

def _placeholder_model(features: np.ndarray) -> np.ndarray:
    """Stub — replace with your trained metabolic risk model inference."""
    rng = np.random.default_rng(seed=int(features.sum()))
    return rng.random(len(features))


def _run_food_identification(image_bytes: bytes) -> dict:
    """
    Bridges the file buffer received from the Flutter client to the
    food_identification_pipeline, which requires a file path.

    Strategy: write the buffer to a NamedTemporaryFile, pass the path to
    the pipeline, then clean up — all within this function''s scope.
    This avoids holding large byte buffers in memory across the async boundary.
    """
    try:
        from ml_compute.vision.food_identification import food_identification_pipeline
    except ImportError:
        # Graceful degradation: ML module may not be installed in all environments
        return {"identified_items": [], "note": "vision module not available"}

    # Density data would come from data/nutrition_db in production
    density_data = {"apple": 0.95, "banana": 0.93, "orange": 0.96}

    # Write buffer to a temp file with the correct extension so OpenCV / YOLO
    # can infer the codec. delete=False is required on Windows.
    with tempfile.NamedTemporaryFile(
        suffix=".jpg", delete=False
    ) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        food_identification_pipeline(tmp_path, density_data)
        # food_identification_pipeline currently prints results;
        # in a production refactor it should return structured data.
        return {"identified_items": [], "note": "vision pipeline executed"}
    finally:
        # Always clean up the temp file, even if the pipeline raises.
        Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
def health_check() -> dict:
    """Liveness probe — Flutter ApiClient.checkHealth() calls this."""
    return {"status": "ok", "service": "aeterna-api"}


@app.post(
    "/meal",
    response_model=MealAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["meal"],
    summary="Analyse a meal image and text description",
)
async def create_meal(
    meal_description: str = Form(
        ...,
        min_length=1,
        max_length=500,
        description="Free-text description of the meal.",
    ),
    image: UploadFile = File(
        ...,
        description="JPEG/PNG meal image captured by the Flutter client.",
    ),
) -> MealAnalysisResponse:
    """
    Accepts a multipart/form-data POST from the Flutter client containing:
      - meal_description: form text field
      - image:            image file (JPEG or PNG)

    Processing pipeline:
      1. Read the full image buffer from the UploadFile.
         (UploadFile.file is a SpooledTemporaryFile — read() gives bytes)
      2. Pass bytes to the food identification bridge.
      3. Build feature vectors for the metabolic model.
      4. Return a MealAnalysisResponse with a finite float life_minute_delta.
    """
    # ── Validate content type ────────────────────────────────────────────────
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image type: {image.content_type}. Use JPEG or PNG.",
        )

    # ── Read the full buffer ─────────────────────────────────────────────────
    # IMPORTANT: await image.read() consumes the stream once.
    # Do NOT call image.read() a second time — it will return b"".
    image_bytes: bytes = await image.read()
    image_size_bytes: int = len(image_bytes)

    if image_size_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Received an empty image file.",
        )

    # ── Run vision pipeline ──────────────────────────────────────────────────
    _run_food_identification(image_bytes)

    # ── Feature engineering (placeholder) ───────────────────────────────────
    text_features = np.array([float(len(meal_description))], dtype=np.float64)
    # Use byte count (not image.size which is a tuple on some UploadFile impls)
    image_features = np.array([float(image_size_bytes)], dtype=np.float64)
    fused_features = np.concatenate([text_features, image_features]).reshape(1, -1)

    # ── Model inference ──────────────────────────────────────────────────────
    raw_delta: float = float(_placeholder_model(fused_features)[0])

    # Guard: ensure we never send NaN/Infinity to Dart (validated by schema too)
    if not math.isfinite(raw_delta):
        raw_delta = 0.0

    # ── Compose explanation ──────────────────────────────────────────────────
    if raw_delta > 0.5:
        explanation = (
            f"This meal is predicted to be beneficial. "
            f"The analysis of '{meal_description}' and the submitted image "
            f"suggests a positive metabolic impact (Δ = {raw_delta:.3f})."
        )
    else:
        explanation = (
            f"This meal may have a negative metabolic impact. "
            f"The analysis of '{meal_description}' and the submitted image "
            f"suggests a below-threshold life-minute delta (Δ = {raw_delta:.3f})."
        )

    return MealAnalysisResponse(
        meal_description=meal_description,
        life_minute_delta=raw_delta,
        explanation=explanation,
        nutrition_breakdown=None,  # Populate from nutrition_db in next iteration
    )
