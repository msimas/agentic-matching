"""Pivot FNDDS's per-nutrient rows (fdc.duckdb's `fndds__food_nutrient`, one row per
(fdc_id, nutrient) pair) into one row per fdc_id with the canonical NUTRIENT_FIELDS
columns (see nutrients.py) -- FNDDS's side of linking/nutrient_check.py's
nutrient-deviation QC signal, the counterpart to off_nutrients.py.

`fndds__food_nutrient.nutrient_id` is NOT `fndds__nutrient.id` (that would return zero
rows for every real FNDDS food -- verified against this project's own fdc.duckdb). It
is `fndds__nutrient.nutrient_nbr`, the standard USDA nutrient number (e.g. "208" =
Energy in KCAL, "203" = Protein, "606" = Fatty acids, total saturated). NUTRIENT_NBRS
below pins the exact number used for each canonical field, confirmed against a live
query rather than assumed from memory: several near-duplicate/archived nutrient names
exist per concept in `fndds__nutrient` (e.g. two rows both named "Energy", in KCAL and
kJ respectively), so the name alone is not a reliable lookup key.

FNDDS has no CatalogSource adapter (see catalog_source.py's docstring for why: it's
the fixed anchor side, not the pluggable one), so this lives standalone rather than as
a CatalogSource field the way off_nutrients.py's flatten does.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from agentic_matching.config import FDC_DUCKDB_PATH, FNDDS_NUTRIENTS_PARQUET
from agentic_matching.nutrients import NUTRIENT_FIELDS

log = logging.getLogger(__name__)

# canonical field -> USDA nutrient_nbr (fndds__nutrient.nutrient_nbr, matched against
# fndds__food_nutrient.nutrient_id). All per-100g, FNDDS's native unit already matches
# NUTRIENT_UNITS (KCAL/G/MG) -- no conversion needed on this side, unlike OFF's.
NUTRIENT_NBRS: dict[str, str] = {
    "energy_kcal": "208",
    "protein_g": "203",
    "fat_g": "204",
    "saturated_fat_g": "606",
    "carbs_g": "205",
    "sugars_g": "269.3",
    "fiber_g": "291",
    "sodium_mg": "307",
    "cholesterol_mg": "601",
}


def _pivot_sql() -> str:
    cases = ",\n        ".join(
        f"MAX(CASE WHEN nutrient_id = '{NUTRIENT_NBRS[field]}' THEN TRY_CAST(amount AS DOUBLE) END) AS {field}"
        for field in NUTRIENT_FIELDS
    )
    return f"""
        SELECT fdc_id,
        {cases}
        FROM fndds__food_nutrient
        GROUP BY fdc_id
    """


def build(force: bool = False, duckdb_path: Path = FDC_DUCKDB_PATH, out_path: Path = FNDDS_NUTRIENTS_PARQUET) -> None:
    """Write `out_path`, one row per fdc_id. No-op if it already exists and
    `force=False` -- same lazy-build pattern profiling.py/off_text.py already use for
    other derived parquets."""
    if out_path.exists() and not force:
        log.info("Already built: %s", out_path)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(duckdb_path))
    out = str(out_path).replace("'", "''")
    con.execute(f"COPY ({_pivot_sql()}) TO '{out}' (FORMAT PARQUET)")
    con.close()
    log.info("Built %s", out_path)
