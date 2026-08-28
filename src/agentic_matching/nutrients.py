"""Canonical per-100g nutrient fields compared by linking/nutrient_check.py's
nutrient-deviation QC signal, plus their units. Defined once here and imported by
both extraction paths (fndds_nutrients.py, off_nutrients.py) and the comparison
itself (linking/nutrient_check.py), so all three agree on the same column names and
units without the list being duplicated three times and risking drift.

The set is taken directly from USDA/ERS's own retail-to-nutrition-database linkage
methodology (technical bulletin TB-1952): "We estimated nutrient deviation on the
following nutrients: calories, cholesterol, fiber, protein, saturated fat, sodium,
total sugars, total carbohydrates, and total fat." That report used this as an
independent quality-control signal on top of text matching -- comparing the two
sides' actual nutrition-facts values catches a match that reads fine textually but is
nutritionally wrong, a failure mode text-based signals (keyword agreement,
correlation checks, the calibration holdout) can't see by construction.

Units: grams for every field except energy (kcal) and sodium/cholesterol (mg, the
unit USDA's own nutrient tables report them in -- OFF reports sodium/cholesterol in
grams, so off_nutrients.py converts). Both sides' raw data are per-100g already
(USDA nutrient tables and OFF's `nutriments[].100g` field), so no serving-size
normalization is needed, only unit conversion.
"""

from __future__ import annotations

# name -> unit, in the order comparisons/reports display them.
NUTRIENT_UNITS: dict[str, str] = {
    "energy_kcal": "kcal",
    "protein_g": "g",
    "fat_g": "g",
    "saturated_fat_g": "g",
    "carbs_g": "g",
    "sugars_g": "g",
    "fiber_g": "g",
    "sodium_mg": "mg",
    "cholesterol_mg": "mg",
}

NUTRIENT_FIELDS: tuple[str, ...] = tuple(NUTRIENT_UNITS)
