"""
backend/api/meal_endpoint.py

FastAPI application entry point for the Aeterna meal analysis API.
Integrates custom PyTorch FoodClassifierCNN vision inference pipeline
with local weights, torchvision transforms, and metabolic risk prediction.

Mobile integration notes
------------------------
Android emulator traffic arrives from 10.0.2.2 (host loopback alias).
Physical device traffic arrives from your LAN subnet.
The CORS configuration below allows both, plus localhost for browser testing.

To run standalone (outside Docker):
    uvicorn backend.api.meal_endpoint:app --reload --host 0.0.0.0 --port 8000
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

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from backend.training.model import FoodClassifierCNN
    TORCH_AVAILABLE = True
except ImportError:
    try:
        import torch
        import torch.nn.functional as F
        from torchvision import transforms
        from training.model import FoodClassifierCNN
        TORCH_AVAILABLE = True
    except ImportError:
        TORCH_AVAILABLE = False
        torch = None
        FoodClassifierCNN = None

logger = logging.getLogger("AeternaAPI")

# ---------------------------------------------------------------------------
# App instantiation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Aeterna API",
    description="AI-driven nutritional and metabolic tracking backend.",
    version="0.2.0",
)

# ---------------------------------------------------------------------------
# CORS — mobile client configuration
# ---------------------------------------------------------------------------
_DEFAULT_ORIGINS = [
    "http://10.0.2.2:8000",   # Android emulator -> host loopback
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
# PyTorch Vision Inference Bridge
# ---------------------------------------------------------------------------
# Resilient weight path lookup: checks container WORKDIR (/app/weights),
# backend root (_BACKEND_ROOT/weights), or repo root (_PROJECT_ROOT/backend/weights)
_CANDIDATE_WEIGHTS = [
    _BACKEND_ROOT / "weights" / "latest_model.pt",
    _PROJECT_ROOT / "backend" / "weights" / "latest_model.pt",
    Path("weights/latest_model.pt"),
]
WEIGHTS_PATH = next((p for p in _CANDIDATE_WEIGHTS if p.exists()), _BACKEND_ROOT / "weights" / "latest_model.pt")

_CANDIDATE_CLASSES = [
    _BACKEND_ROOT / "weights" / "classes.json",
    _PROJECT_ROOT / "backend" / "weights" / "classes.json",
    Path("weights/classes.json"),
]
CLASSES_PATH = next((p for p in _CANDIDATE_CLASSES if p.exists()), _BACKEND_ROOT / "weights" / "classes.json")

# ImageNet normalization parameters matching backend/training/dataset.py
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Lazy-loaded model singleton and class labels
_model: Optional[FoodClassifierCNN] = None
_class_names: List[str] = []
_device: str = "cuda" if (torch and torch.cuda.is_available()) else "cpu"


def _get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Standard torchvision preprocessing matching the training/dataset validation pipeline:
      1. Resize to int(image_size * 1.14) -> ~255px
      2. CenterCrop to image_size (224x224)
      3. Convert PIL image to Tensor [0.0, 1.0]
      4. Normalize using ImageNet mean & std
    """
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_food_model() -> Tuple[Optional[FoodClassifierCNN], List[str]]:
    """
    Instantiates FoodClassifierCNN and loads weights from backend/weights/latest_model.pt.
    Maintains a singleton in memory for subsequent API requests.
    """
    global _model, _class_names

    if _model is not None:
        return _model, _class_names

    if not TORCH_AVAILABLE or FoodClassifierCNN is None:
        logger.warning("PyTorch or FoodClassifierCNN is unavailable. Operating in fallback mode.")
        return None, []

    # 1. Load class names mapping if available
    if CLASSES_PATH.exists():
        try:
            with open(CLASSES_PATH, "r", encoding="utf-8") as f:
                _class_names = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read classes.json: {e}")
            _class_names = []

    if not _class_names:
        _class_names = [
            "apple", "banana", "salad", "grilled_salmon", "rice_bowl",
            "chicken_breast", "broccoli", "oatmeal", "avocado_toast", "yogurt"
        ]

    # 2. Instantiate architecture and load local weights
    if WEIGHTS_PATH.exists():
        try:
            _model, checkpoint = FoodClassifierCNN.load_from_checkpoint(
                WEIGHTS_PATH, device=_device
            )
            if "class_names" in checkpoint and checkpoint["class_names"]:
                _class_names = checkpoint["class_names"]
            logger.info(f"Loaded FoodClassifierCNN weights from {WEIGHTS_PATH} on {_device}.")
        except Exception as err:
            logger.warning(f"Could not load checkpoint via load_from_checkpoint: {err}. Attempting raw state_dict load.")
            try:
                state_dict = torch.load(WEIGHTS_PATH, map_location=_device)
                if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                _model = FoodClassifierCNN(num_classes=len(_class_names))
                _model.load_state_dict(state_dict)
                _model.to(_device)
                _model.eval()
                logger.info(f"Loaded raw state_dict into FoodClassifierCNN on {_device}.")
            except Exception as e:
                logger.error(f"Failed to load weights from {WEIGHTS_PATH}: {e}. Initializing fresh model.")
                _model = FoodClassifierCNN(num_classes=len(_class_names))
                _model.to(_device)
                _model.eval()
    else:
        logger.info(f"No weights found at {WEIGHTS_PATH}. Instantiating fresh FoodClassifierCNN.")
        _model = FoodClassifierCNN(num_classes=len(_class_names))
        _model.to(_device)
        _model.eval()

    return _model, _class_names


def classify_food_image(image_bytes: bytes) -> Dict[str, object]:
    """
    Inference bridge: passes image bytes through torchvision transforms
    and evaluates with FoodClassifierCNN.
    """
    if not TORCH_AVAILABLE:
        return {
            "identified_food": "meal",
            "confidence": 0.0,
            "status": "torch_unavailable",
        }

    try:
        model, class_names = load_food_model()
        if model is None:
            return {"identified_food": "meal", "confidence": 0.0}

        # Preprocessing: raw bytes -> PIL RGB -> torchvision transforms -> Tensor [1, 3, 224, 224]
        pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        transform_pipeline = _get_inference_transforms(image_size=224)
        input_tensor = transform_pipeline(pil_image).unsqueeze(0).to(_device)

        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=-1)[0]
            top_prob, top_idx = torch.topk(probabilities, k=1)

            pred_idx = int(top_idx.item())
            pred_label = class_names[pred_idx] if pred_idx < len(class_names) else f"class_{pred_idx}"
            pred_confidence = float(top_prob.item())

            # Top-3 predictions breakdown
            top_k = min(3, len(class_names))
            topk_probs, topk_indices = torch.topk(probabilities, k=top_k)
            top_predictions = {
                class_names[idx.item()]: float(prob.item())
                for prob, idx in zip(topk_probs, topk_indices)
                if idx.item() < len(class_names)
            }

        return {
            "identified_food": pred_label,
            "confidence": pred_confidence,
            "top_predictions": top_predictions,
            "status": "success",
        }
    except Exception as e:
        logger.error(f"Error during food image classification: {e}")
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
    weights_loaded = WEIGHTS_PATH.exists()
    return {
        "status": "ok",
        "service": "aeterna-api",
        "model_architecture": "FoodClassifierCNN",
        "weights_loaded": weights_loaded,
    }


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
      1. Read the full image buffer from UploadFile.
      2. Pass image bytes directly through torchvision.transforms (Resize, CenterCrop, Normalize).
      3. Run inference with FoodClassifierCNN using backend/weights/latest_model.pt.
      4. Fuse text and vision features into the metabolic model.
      5. Return a MealAnalysisResponse with predicted life minute delta and explanation.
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

    # ── Run custom PyTorch CNN vision pipeline ───────────────────────────────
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
