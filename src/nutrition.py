"""Pure-Python arithmetic: gram ranges x per-100g values.

The LLM never computes or guesses a nutritional number.
All arithmetic is done here in plain Python.
"""

import logging

import pandas as pd

import config
from src.schema import NutrientRange, NutritionResult, ResolvedServing

logger = logging.getLogger(__name__)

# Nutrient columns in ifct.csv (per 100g values)
NUTRIENT_COLUMNS: list[str] = [
    "energy", "protein", "carb", "sugar", "fat",
    "satfat", "fibre", "sodium", "potassium", "calcium", "iron",
]

# Units for each nutrient
NUTRIENT_UNITS: dict[str, str] = {
    "energy": "kcal",
    "protein": "g",
    "carb": "g",
    "sugar": "g",
    "fat": "g",
    "satfat": "g",
    "fibre": "g",
    "sodium": "mg",
    "potassium": "mg",
    "calcium": "mg",
    "iron": "mg",
}

# Display names
NUTRIENT_DISPLAY: dict[str, str] = {
    "energy": "Energy",
    "protein": "Protein",
    "carb": "Carbohydrates",
    "sugar": "Sugar",
    "fat": "Total Fat",
    "satfat": "Saturated Fat",
    "fibre": "Fibre",
    "sodium": "Sodium",
    "potassium": "Potassium",
    "calcium": "Calcium",
    "iron": "Iron",
}

# Module-level cache
_ifct_df: pd.DataFrame | None = None


def load_ifct() -> pd.DataFrame:
    """Load ifct.csv into DataFrame, indexed by code."""
    global _ifct_df
    if _ifct_df is not None:
        return _ifct_df

    csv_path = config.DATA_DIR / "ifct.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"IFCT file not found: {csv_path}")

    _ifct_df = pd.read_csv(csv_path, encoding="utf-8")
    _ifct_df["code"] = _ifct_df["code"].str.strip()
    _ifct_df = _ifct_df.set_index("code")
    logger.info("Loaded IFCT data: %d entries", len(_ifct_df))
    return _ifct_df


def compute_nutrition(
    items: list[ResolvedServing],
    ifct_df: pd.DataFrame | None = None,
) -> NutritionResult:
    """
    For each item: gram_range x (per-100g value / 100) -> nutrient low/high.
    Sum across all items for totals.

    Returns NutritionResult with per-item data and total ranges.
    """
    if ifct_df is None:
        ifct_df = load_ifct()

    all_item_ranges: list[list[NutrientRange]] = []

    for item in items:
        item_nutrients = _item_nutrients(item, ifct_df)
        all_item_ranges.append(item_nutrients)

    totals = _sum_ranges(all_item_ranges)

    return NutritionResult(items=items, totals=totals)


def _item_nutrients(
    item: ResolvedServing,
    ifct_df: pd.DataFrame,
) -> list[NutrientRange]:
    """Compute nutrient ranges for a single resolved serving."""
    food_code = item.food_code

    if food_code not in ifct_df.index:
        logger.warning("Food code %s not found in IFCT data", food_code)
        return [
            NutrientRange(
                nutrient=NUTRIENT_DISPLAY.get(col, col),
                low=0.0,
                high=0.0,
                unit=NUTRIENT_UNITS.get(col, ""),
            )
            for col in NUTRIENT_COLUMNS
        ]

    row = ifct_df.loc[food_code]
    result = []

    for col in NUTRIENT_COLUMNS:
        per_100g = float(row.get(col, 0.0))

        # gram_range x (per-100g / 100)
        val_low = round(item.gram_low * per_100g / 100.0, 2)
        val_high = round(item.gram_high * per_100g / 100.0, 2)

        result.append(
            NutrientRange(
                nutrient=NUTRIENT_DISPLAY.get(col, col),
                low=val_low,
                high=val_high,
                unit=NUTRIENT_UNITS.get(col, ""),
            )
        )

    return result


def _sum_ranges(all_ranges: list[list[NutrientRange]]) -> list[NutrientRange]:
    """Sum nutrient ranges across multiple items."""
    if not all_ranges:
        return [
            NutrientRange(
                nutrient=NUTRIENT_DISPLAY.get(col, col),
                low=0.0,
                high=0.0,
                unit=NUTRIENT_UNITS.get(col, ""),
            )
            for col in NUTRIENT_COLUMNS
        ]

    # Initialize sums
    n_nutrients = len(NUTRIENT_COLUMNS)
    sum_low = [0.0] * n_nutrients
    sum_high = [0.0] * n_nutrients

    for item_ranges in all_ranges:
        for i, nr in enumerate(item_ranges):
            sum_low[i] += nr.low
            sum_high[i] += nr.high

    totals = []
    for i, col in enumerate(NUTRIENT_COLUMNS):
        totals.append(
            NutrientRange(
                nutrient=NUTRIENT_DISPLAY.get(col, col),
                low=round(sum_low[i], 2),
                high=round(sum_high[i], 2),
                unit=NUTRIENT_UNITS.get(col, ""),
            )
        )

    return totals
