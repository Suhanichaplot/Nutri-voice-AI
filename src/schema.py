"""All Pydantic models for the NutriVoice AI pipeline."""

from pydantic import BaseModel, Field
from typing import Optional


# ── Speech ──────────────────────────────────────────────

class TranscriptResult(BaseModel):
    """Output of the speech module."""
    raw_text: str                              # transcript in native script
    language: str                              # ISO 639-1 code detected
    language_confidence: float                 # 0-1
    audio_duration_s: float


# ── Parser (Gemini output) ──────────────────────────────

class ParsedFoodItem(BaseModel):
    """Single food item extracted by Gemini."""
    spoken_term: str                           # original script
    english_guess: str                         # best English equivalent
    quantity: float = Field(default=1.0)
    unit: str = Field(default="serving")
    qty_confidence: float = Field(ge=0.0, le=1.0)


class ParsedMealResponse(BaseModel):
    """Top-level Gemini response wrapper — strict validation."""
    items: list[ParsedFoodItem]


# ── Matcher ─────────────────────────────────────────────

class MatchResult(BaseModel):
    """Resolution of one spoken term to a canonical code."""
    food_code: str
    canonical_name: str
    confidence: float
    method: str                                # "exact_alias" | "fuzzy" | "semantic"


class UnmatchedTerm(BaseModel):
    """Term that could not be resolved."""
    spoken_term: str
    english_guess: str
    reason: str


# ── Servings ────────────────────────────────────────────

class ResolvedServing(BaseModel):
    """A food item after serving expansion."""
    food_code: str
    canonical_name: str
    spoken_term: str
    input_qty: float
    input_unit: str
    resolved_count: Optional[float] = None     # e.g. 2 pieces
    gram_low: float
    gram_high: float
    qty_assumed: bool                          # True if quantity was unstated
    match_method: str
    match_confidence: float


# ── Nutrition ───────────────────────────────────────────

class NutrientRange(BaseModel):
    """Low–high range for a single nutrient."""
    nutrient: str
    low: float
    high: float
    unit: str                                  # "kcal", "g", "mg"


class NutritionResult(BaseModel):
    """Full nutrition output for the entire meal."""
    items: list[ResolvedServing]
    totals: list[NutrientRange]
