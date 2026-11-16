"""
shared/schemas/meal.py

Cross-module Pydantic schemas for the Meal domain.
These models are the single source of truth for the JSON contract between
the FastAPI backend and the Flutter client.

Serialization notes (Dart interop):
  - All numeric fields use plain Python `float`, NOT numpy types.
    FastAPI''s jsonable_encoder coerces numpy.float64 → Python float, but
    explicit typing here documents the contract and prevents silent breakage
    if models bypass the encoder.
  - Field names stay snake_case — Dart''s json_serializable handles the mapping
    via @JsonKey or a naming convention setting in build.yaml.
  - Optional fields carry a default of None so Dart can treat them as nullable
    without requiring a custom fromJson fallback.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class MealRequest(BaseModel):
    """
    Companion schema to the multipart /meal endpoint.
    The image is handled as an UploadFile (FastAPI) rather than a Pydantic field,
    so only the text portion of the request is modelled here.
    """
    description: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Free-text description of the meal submitted by the user.",
        examples=["grilled salmon with quinoa and steamed broccoli"],
    )


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class NutritionBreakdown(BaseModel):
    """
    Per-macronutrient and micronutrient breakdown.
    All values are in grams unless noted.
    """
    calories_kcal: float = Field(0.0, ge=0)
    protein_g: float = Field(0.0, ge=0)
    carbohydrates_g: float = Field(0.0, ge=0)
    fat_g: float = Field(0.0, ge=0)
    fibre_g: float = Field(0.0, ge=0)
    sugar_g: float = Field(0.0, ge=0)


class MealAnalysisResponse(BaseModel):
    """
    JSON response returned by POST /meal.

    Dart deserialization contract:
      meal_description   → String
      life_minute_delta  → double  (JSON number, never NaN/Infinity — validated below)
      explanation        → String
      nutrition_breakdown → Map<String, dynamic>? (nullable)
    """
    meal_description: str
    life_minute_delta: float = Field(
        ...,
        description=(
            "Predicted impact on the user''s ''life minutes''. "
            "Positive values are beneficial; negative values indicate a metabolic cost."
        ),
    )
    explanation: str
    nutrition_breakdown: Optional[NutritionBreakdown] = None

    @field_validator("life_minute_delta")
    @classmethod
    def must_be_finite(cls, v: float) -> float:
        """
        Dart''s JSON parser will throw if it receives NaN or Infinity.
        This validator gates the response before it hits the wire.
        """
        import math
        if not math.isfinite(v):
            raise ValueError(
                f"life_minute_delta must be a finite float, got {v!r}. "
                "Check that the upstream ML model returns a valid scalar."
            )
        return float(v)  # Coerce numpy.float64 → Python float


# ---------------------------------------------------------------------------
# Legacy compat (kept for internal usage that may still reference Meal directly)
# ---------------------------------------------------------------------------

class Meal(BaseModel):
    """Minimal legacy schema — prefer MealRequest / MealAnalysisResponse."""
    description: str
