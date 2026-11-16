"""
backend/api/meal_endpoint.py

FastAPI application entry point for the Aeterna meal analysis API.
Production MLOps: Lightweight ONNX Runtime inference engine using
PIL, NumPy, and onnxruntime.InferenceSession.

Mobile integration notes
------------------------
Android emulator traffic arrives from 10.0.2.2 (host loopback alias).
Physical device traffic arrives from your LAN subnet.
The CORS configuration below allows both, plus localhost for browser testing.

To run standalone (outside Docker):
    uvicorn backend.api.meal_endpoint:app --reload --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# ---------------------------------------------------------------------------
# Path bootstrap — allow imports whether run from repo root, backend/, or container
# ---------------------------------------------------------------------------
_DIR = Path(__file__).resolve().parent
_BACKEND_ROOT = _DIR.parent
_PROJECT_ROOT = _BACKEND_ROOT.parent

for p in [str(_BACKEND_ROOT), str(_PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from shared.schemas.meal import MealAnalysisResponse, NutritionBreakdown
except ImportError:
    from backend.shared.schemas.meal import MealAnalysisResponse, NutritionBreakdown

logger = logging.getLogger("AeternaAPI")

# ---------------------------------------------------------------------------
# App instantiation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Aeterna API",
    description="AI-driven nutritional and metabolic tracking backend powered by ONNX Runtime.",
    version="0.3.0",
)

# ---------------------------------------------------------------------------
# CORS — mobile client configuration
# ---------------------------------------------------------------------------
_DEFAULT_ORIGINS = [
    "http://10.0.2.2:8000",   # Android emulator -> host loopback
    "http://10.0.2.2:8080",
    "http://10.0.2.2",
    "http://localhost:8000",   # Browser / web dev
    "http://localhost:8080",
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:8080",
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
# ONNX Inference Bridge Configuration
# ---------------------------------------------------------------------------
# Resilient model path lookup: checks container WORKDIR (/app/weights),
# backend root (_BACKEND_ROOT/weights), or repo root (_PROJECT_ROOT/backend/weights)
_CANDIDATE_ONNX = [
    _BACKEND_ROOT / "weights" / "food_classifier.onnx",
    _PROJECT_ROOT / "backend" / "weights" / "food_classifier.onnx",
    Path("weights/food_classifier.onnx"),
]
ONNX_MODEL_PATH = next((p for p in _CANDIDATE_ONNX if p.exists()), _BACKEND_ROOT / "weights" / "food_classifier.onnx")

_CANDIDATE_CLASSES = [
    _BACKEND_ROOT / "weights" / "classes.json",
    _PROJECT_ROOT / "backend" / "weights" / "classes.json",
    Path("weights/classes.json"),
]
CLASSES_PATH = next((p for p in _CANDIDATE_CLASSES if p.exists()), _BACKEND_ROOT / "weights" / "classes.json")

# Standard ImageNet normalization parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Lazy-loaded session singleton and class labels
_session: Optional[ort.InferenceSession] = None
_input_name: Optional[str] = None
_output_name: Optional[str] = None
_class_names: List[str] = []


def preprocess_image(image_bytes: bytes, image_size: int = 224) -> np.ndarray:
    """
    Pure PIL and NumPy image preprocessing pipeline.
    Standard preprocessing pipeline:
      1. Decodes raw bytes to PIL RGB.
      2. Resizes shorter dimension to int(image_size * 1.14) (255px) with Bilinear filtering.
      3. Performs CenterCrop to (image_size, image_size) (224x224).
      4. Normalizes pixel values to [0.0, 1.0].
      5. Applies ImageNet channel normalization: (x - mean) / std.
      6. Transposes from HWC (224, 224, 3) to CHW (3, 224, 224).
      7. Adds batch dimension: (1, 3, 224, 224) float32.
    """
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # 1. Resize shorter dimension to target (int(224 * 1.14))
    target_short = int(image_size * 1.14)
    w, h = image.size
    if w < h:
        new_w = target_short
        new_h = int(h * (target_short / w))
    else:
        new_h = target_short
        new_w = int(w * (target_short / h))
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # 2. Center crop to (image_size, image_size)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    right = left + image_size
    bottom = top + image_size
    image = image.crop((left, top, right, bottom))

    # 3. Convert to float32 NumPy array in range [0.0, 1.0]
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # 4. Standard ImageNet channel normalization
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

    # 5. Transpose HWC -> CHW
    arr = np.transpose(arr, (2, 0, 1))

    # 6. Add batch dimension -> (1, 3, 224, 224)
    return np.expand_dims(arr, axis=0).astype(np.float32)


def load_food_model() -> Tuple[Optional[ort.InferenceSession], Optional[str], List[str]]:
    """
    Loads and caches the ONNX Runtime InferenceSession for food classification.
    Uses onnxruntime.InferenceSession with CPUExecutionProvider.
    """
    global _session, _input_name, _output_name, _class_names

    if _session is not None and _input_name is not None:
        return _session, _input_name, _class_names

    # 1. Load class labels from classes.json if available
    if CLASSES_PATH.exists():
        try:
            with open(CLASSES_PATH, "r", encoding="utf-8") as f:
                _class_names = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load classes.json: {e}")
            _class_names = []

    if not _class_names:
        _class_names = [
            "apple", "banana", "salad", "grilled_salmon", "rice_bowl",
            "chicken_breast", "broccoli", "oatmeal", "avocado_toast", "yogurt"
        ]

    # 2. Instantiate ONNX InferenceSession
    if ONNX_MODEL_PATH.exists():
        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 2

            _session = ort.InferenceSession(
                str(ONNX_MODEL_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _input_name = _session.get_inputs()[0].name
            _output_name = _session.get_outputs()[0].name
            logger.info(f"Loaded ONNX InferenceSession from {ONNX_MODEL_PATH} (Input: {_input_name})")
        except Exception as e:
            logger.error(f"Failed to initialize ONNX InferenceSession from {ONNX_MODEL_PATH}: {e}")
            _session = None
            _input_name = None
    else:
        logger.warning(f"ONNX model file not found at {ONNX_MODEL_PATH}")
        _session = None
        _input_name = None

    return _session, _input_name, _class_names


def classify_food_image(image_bytes: bytes) -> Dict[str, object]:
    """
    Inference bridge: preprocesses image bytes and evaluates with onnxruntime.InferenceSession.
    Computes class probabilities via pure NumPy softmax.
    """
    session, input_name, class_names = load_food_model()

    if session is None or input_name is None:
        return {
            "identified_food": "meal",
            "confidence": 0.0,
            "status": "model_unavailable",
        }

    try:
        # Preprocessing: raw bytes -> normalized (1, 3, 224, 224) float32 array
        input_tensor = preprocess_image(image_bytes, image_size=224)

        # ONNX runtime inference execution
        outputs = session.run(None, {input_name: input_tensor})
        logits = outputs[0]  # Shape: (1, num_classes)

        # Numerically stable Softmax in pure NumPy
        shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted_logits)
        probabilities = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True))[0]

        top_idx = int(np.argmax(probabilities))
        pred_label = class_names[top_idx] if top_idx < len(class_names) else f"class_{top_idx}"
        confidence = float(probabilities[top_idx])

        # Top-3 predictions breakdown
        top_k = min(3, len(class_names))
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        top_predictions = {
            class_names[idx]: float(probabilities[idx])
            for idx in top_indices
            if idx < len(class_names)
        }

        return {
            "identified_food": pred_label,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "status": "success",
        }
    except Exception as e:
        logger.error(f"Error during ONNX food classification: {e}")
        return {
            "identified_food": "meal",
            "confidence": 0.0,
            "error": str(e),
            "status": "error",
        }


# ---------------------------------------------------------------------------
# Metabolic Risk Model (Placeholder stub)
# ---------------------------------------------------------------------------

def _placeholder_model(features: np.ndarray) -> np.ndarray:
    """Stub — replace with your trained metabolic risk model inference."""
    rng = np.random.default_rng(seed=int(features.sum()))
    return rng.random(len(features))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
def health_check() -> dict:
    """Liveness probe — Flutter ApiClient.checkHealth() calls this."""
    session, _, class_names = load_food_model()
    return {
        "status": "ok",
        "service": "aeterna-api",
        "inference_engine": "ONNX Runtime (CPU)",
        "model_file": "food_classifier.onnx",
        "model_loaded": session is not None,
        "classes_count": len(class_names),
    }


@app.post(
    "/meal",
    response_model=MealAnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["meal"],
    summary="Analyse a meal image and text description via ONNX Runtime",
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
      1. Read full image buffer from UploadFile.
      2. Pass image bytes through pure NumPy/PIL preprocessing (Resize, CenterCrop, Normalize).
      3. Run low-latency inference using ONNX Runtime (food_classifier.onnx).
      4. Fuse text and vision features into the metabolic model.
      5. Return MealAnalysisResponse with predicted life minute delta and explanation.
    """
    # ── Validate content type ────────────────────────────────────────────────
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image type: {image.content_type}. Use JPEG or PNG.",
        )

    # ── Read the full buffer ─────────────────────────────────────────────────
    image_bytes: bytes = await image.read()
    image_size_bytes: int = len(image_bytes)

    if image_size_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Received an empty image file.",
        )

    # ── Run ONNX Runtime vision pipeline ─────────────────────────────────────
    vision_result = classify_food_image(image_bytes)
    identified_food = str(vision_result.get("identified_food", "meal"))
    confidence = float(vision_result.get("confidence", 0.0))

    # ── Feature engineering & Multimodal fusion ──────────────────────────────
    text_features = np.array([float(len(meal_description))], dtype=np.float64)
    image_features = np.array([float(image_size_bytes)], dtype=np.float64)
    vision_confidence_feature = np.array([confidence], dtype=np.float64)
    fused_features = np.concatenate([text_features, image_features, vision_confidence_feature]).reshape(1, -1)

    # ── Model inference ──────────────────────────────────────────────────────
    raw_delta: float = float(_placeholder_model(fused_features)[0])

    # Guard: ensure we never send NaN/Infinity to Dart
    if not math.isfinite(raw_delta):
        raw_delta = 0.0

    # ── Compose explanation ──────────────────────────────────────────────────
    confidence_pct = confidence * 100.0
    food_formatted = identified_food.replace("_", " ").title()

    if raw_delta > 0.5:
        explanation = (
            f"This meal is predicted to be beneficial. "
            f"Visual classification identified '{food_formatted}' ({confidence_pct:.1f}% confidence) "
            f"alongside description '{meal_description}', suggesting a positive metabolic impact (Δ = {raw_delta:.3f})."
        )
    else:
        explanation = (
            f"This meal may have a negative metabolic impact. "
            f"Visual classification identified '{food_formatted}' ({confidence_pct:.1f}% confidence) "
            f"alongside description '{meal_description}', suggesting a below-threshold life-minute delta (Δ = {raw_delta:.3f})."
        )

    return MealAnalysisResponse(
        meal_description=meal_description,
        life_minute_delta=raw_delta,
        explanation=explanation,
        nutrition_breakdown=None,
    )
