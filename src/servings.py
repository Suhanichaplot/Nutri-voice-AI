"""Serving expansion and composite dish decomposition.

Maps (food, unit) to gram ranges using servings.csv.
Composite dishes (pav bhaji, thali) are decomposed via recipes.csv
into their component foods with range-based gram weights.
"""

import logging
from typing import Union

import pandas as pd

import config
from src.schema import MatchResult, ResolvedServing, UnmatchedTerm

logger = logging.getLogger(__name__)

# Module-level caches
_servings_df: pd.DataFrame | None = None
_recipes_df: pd.DataFrame | None = None

# Threshold below which we consider quantity as "unstated"
QTY_ASSUMED_THRESHOLD = 0.3


def load_servings_table() -> pd.DataFrame:
    """Load servings.csv -> DataFrame with columns:
    food_code, unit, count, std_weight_low, std_weight_high.
    """
    global _servings_df
    if _servings_df is not None:
        return _servings_df

    csv_path = config.DATA_DIR / "servings.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Servings file not found: {csv_path}")

    _servings_df = pd.read_csv(csv_path, encoding="utf-8")
    # Normalize unit column
    _servings_df["unit"] = _servings_df["unit"].str.strip().str.lower()
    _servings_df["food_code"] = _servings_df["food_code"].str.strip()
    logger.info("Loaded %d serving entries", len(_servings_df))
    return _servings_df


def load_recipes_table() -> pd.DataFrame:
    """Load recipes.csv -> DataFrame with columns:
    composite_code, component_code, component_grams_low, component_grams_high.
    """
    global _recipes_df
    if _recipes_df is not None:
        return _recipes_df

    csv_path = config.DATA_DIR / "recipes.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Recipes file not found: {csv_path}")

    _recipes_df = pd.read_csv(csv_path, encoding="utf-8")
    _recipes_df["composite_code"] = _recipes_df["composite_code"].str.strip()
    _recipes_df["component_code"] = _recipes_df["component_code"].str.strip()
    logger.info("Loaded %d recipe entries", len(_recipes_df))
    return _recipes_df


def expand_serving(
    match: Union[MatchResult, UnmatchedTerm],
    quantity: float,
    unit: str,
    qty_confidence: float,
    spoken_term: str,
    servings_df: pd.DataFrame | None = None,
    recipes_df: pd.DataFrame | None = None,
    food_names: dict[str, str] | None = None,
) -> list[ResolvedServing]:
    """
    Expand a matched food item into resolved gram ranges.

    - Looks up (food_code, unit) in servings table for count + gram range.
    - If composite dish, decomposes via recipes table into components.
    - Multiplies by quantity.
    - If quantity unstated (qty_confidence < 0.3), defaults to 1 serving
      at low confidence with qty_assumed=True.

    Returns list (>1 for composite dishes that decompose).
    Returns empty list if match is an UnmatchedTerm.
    """
    if isinstance(match, UnmatchedTerm):
        return []

    if servings_df is None:
        servings_df = load_servings_table()
    if recipes_df is None:
        recipes_df = load_recipes_table()

    food_code = match.food_code
    canonical_name = match.canonical_name
    match_method = match.method
    match_confidence = match.confidence

    qty_assumed = qty_confidence < QTY_ASSUMED_THRESHOLD

    # If quantity is unstated, default to 1
    if qty_assumed:
        quantity = 1.0

    # Check if this is a composite dish
    composite_rows = recipes_df[recipes_df["composite_code"] == food_code]
    if not composite_rows.empty:
        return _decompose_composite(
            food_code=food_code,
            quantity=quantity,
            spoken_term=spoken_term,
            qty_assumed=qty_assumed,
            match_method=match_method,
            match_confidence=match_confidence,
            recipes_df=recipes_df,
            servings_df=servings_df,
            food_names=food_names,
        )

    # Simple (non-composite) item
    return [
        _resolve_simple(
            food_code=food_code,
            canonical_name=canonical_name,
            quantity=quantity,
            unit=unit,
            spoken_term=spoken_term,
            qty_assumed=qty_assumed,
            match_method=match_method,
            match_confidence=match_confidence,
            servings_df=servings_df,
        )
    ]


def _resolve_simple(
    food_code: str,
    canonical_name: str,
    quantity: float,
    unit: str,
    spoken_term: str,
    qty_assumed: bool,
    match_method: str,
    match_confidence: float,
    servings_df: pd.DataFrame,
) -> ResolvedServing:
    """Resolve a single non-composite food item to gram range."""
    unit_norm = unit.strip().lower()

    # Look up in servings table
    mask = (servings_df["food_code"] == food_code) & (servings_df["unit"] == unit_norm)
    rows = servings_df[mask]

    if rows.empty:
        # Try "serving" as fallback unit
        mask_fallback = (servings_df["food_code"] == food_code) & (
            servings_df["unit"] == "serving"
        )
        rows = servings_df[mask_fallback]

    if not rows.empty:
        row = rows.iloc[0]
        count = float(row["count"])
        weight_low = float(row["std_weight_low"])
        weight_high = float(row["std_weight_high"])

        # Apply quantity multiplier
        gram_low = quantity * weight_low
        gram_high = quantity * weight_high
        resolved_count = quantity * count
    else:
        # No serving data found — use reasonable defaults (100g per serving)
        logger.warning(
            "No serving data for (%s, %s), using 100g default", food_code, unit_norm
        )
        gram_low = quantity * 80.0
        gram_high = quantity * 120.0
        resolved_count = quantity

    return ResolvedServing(
        food_code=food_code,
        canonical_name=canonical_name,
        spoken_term=spoken_term,
        input_qty=quantity,
        input_unit=unit,
        resolved_count=resolved_count,
        gram_low=round(gram_low, 1),
        gram_high=round(gram_high, 1),
        qty_assumed=qty_assumed,
        match_method=match_method,
        match_confidence=match_confidence,
    )


def _decompose_composite(
    food_code: str,
    quantity: float,
    spoken_term: str,
    qty_assumed: bool,
    match_method: str,
    match_confidence: float,
    recipes_df: pd.DataFrame,
    servings_df: pd.DataFrame,
    food_names: dict[str, str] | None = None,
) -> list[ResolvedServing]:
    """Break composite dish into component ResolvedServings."""
    if food_names is None:
        from src.matcher import load_food_names
        food_names = load_food_names()

    components = recipes_df[recipes_df["composite_code"] == food_code]
    result = []

    for _, row in components.iterrows():
        comp_code = str(row["component_code"]).strip()
        comp_grams_low = float(row["component_grams_low"]) * quantity
        comp_grams_high = float(row["component_grams_high"]) * quantity
        comp_name = food_names.get(comp_code, comp_code)

        result.append(
            ResolvedServing(
                food_code=comp_code,
                canonical_name=comp_name,
                spoken_term=f"{spoken_term} ({comp_name})",
                input_qty=quantity,
                input_unit="composite",
                resolved_count=quantity,
                gram_low=round(comp_grams_low, 1),
                gram_high=round(comp_grams_high, 1),
                qty_assumed=qty_assumed,
                match_method=match_method,
                match_confidence=match_confidence,
            )
        )

    logger.info(
        "Decomposed composite %s into %d components", food_code, len(result)
    )
    return result
