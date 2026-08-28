"""Flatten Open Food Facts' `nutriments` struct array into one row per product with
the canonical NUTRIENT_FIELDS columns (see nutrients.py) -- OFF's side of
linking/nutrient_check.py's nutrient-deviation QC signal, the counterpart to
fndds_nutrients.py.

Kept separate from off_text.py's search-text flattening: a different consumer
(nutrient_check.py, not blocking/attribute mining) with a different cost profile
(only the linking stage needs this, so it's built lazily, not unconditionally the way
off_search_text.parquet is).

`nutriments` is genuinely messy data, verified against a real sample of this
project's own food.parquet: the SAME nutrient name (e.g. "sodium") appears with unit
"g", "mg", "µg", an empty string, NULL, and even a garbage non-ASCII unit string on
different rows. There is no dataset-wide guarantee of a consistent unit per nutrient
the way FNDDS's nutrient tables have (see fndds_nutrients.py). So every value here is
converted via its OWN row's recorded `unit`, not assumed; a row whose unit isn't one
of the recognized mass units (g/mg/µg/kg) is treated as missing (NULL) for that field
rather than guessed at -- consistent with nutrient_check.py's "only compare fields
present on both sides" design, a field this project can't confidently convert should
never silently pass through as if it were.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from agentic_matching.config import OFF_NUTRIENTS_PARQUET, OFF_PARQUET
from agentic_matching.nutrients import NUTRIENT_FIELDS

log = logging.getLogger(__name__)

# canonical field -> (OFF nutriments[].name, target unit). Every field here is a mass
# unit convertible to grams; sodium/cholesterol are then further scaled to mg (see
# nutrients.py's NUTRIENT_UNITS) to match FNDDS's native unit for those two.
_OFF_NAME_BY_FIELD: dict[str, str] = {
    "protein_g": "proteins",
    "fat_g": "fat",
    "saturated_fat_g": "saturated-fat",
    "carbs_g": "carbohydrates",
    "sugars_g": "sugars",
    "fiber_g": "fiber",
    "sodium_mg": "sodium",
    "cholesterol_mg": "cholesterol",
}

# Recognized mass units -> multiplier to grams. Anything else (empty string, NULL, an
# unrecognized/garbage unit) is treated as unconvertible, not guessed at. `{unit}` is
# filled in per call with the actual struct-field-access expression for the matched
# element's unit (see _mass_field_sql) -- not a correlated FROM-clause alias:
# DuckDB's binder does not allow a scalar subquery to `unnest()` an outer row's array
# column and reference it in the subquery's WHERE clause (verified directly --
# "Referenced table n not found"), so every extraction here instead goes through
# list_filter(...)[1] plus a literal struct-field access, which DuckDB evaluates as a
# plain expression on the outer row with no such restriction.
_MASS_TO_GRAMS_CASE = """CASE lower({unit})
        WHEN 'g' THEN 1.0
        WHEN 'mg' THEN 0.001
        WHEN 'µg' THEN 0.000001
        WHEN 'kg' THEN 1000.0
        ELSE NULL
    END"""

_MG_FIELDS = {"sodium_mg", "cholesterol_mg"}


def _mass_field_sql(field: str) -> str:
    off_name = _OFF_NAME_BY_FIELD[field]
    # list_filter(...)[1] is NULL when no element matches (or the array is empty);
    # DuckDB propagates NULL through a struct field access on a NULL struct (verified
    # directly), so this stays NULL rather than erroring when off_name isn't present.
    matched = f"list_filter(nutriments, n -> n.name = '{off_name}')[1]"
    to_grams = _MASS_TO_GRAMS_CASE.format(unit=f"({matched}).unit")
    grams_expr = f'({matched})."100g" * {to_grams}'
    value_expr = f"({grams_expr}) * 1000" if field in _MG_FIELDS else grams_expr
    return f"{value_expr} AS {field}"


def _energy_field_sql() -> str:
    # OFF reports "energy-kcal" directly in kcal on the rows that carry it; only
    # accept unit values that are actually kcal (the sample data also showed a
    # garbage non-English unit string on this exact field once -- reject anything
    # else rather than silently including an unconvertible value).
    matched = "list_filter(nutriments, n -> n.name = 'energy-kcal')[1]"
    return f"""CASE WHEN lower(({matched}).unit) IN ('kcal', 'kilocalorie')
        THEN ({matched})."100g" ELSE NULL END AS energy_kcal"""


def flatten(raw_path: str, out_path: str) -> None:
    """The struct-extraction step itself, `(raw_path, out_path) -> None`, matching
    off_text.py::flatten's signature -- this is what `catalog_source.py`'s
    `CatalogSource.flatten_nutrients_sql` points at for OFF_SOURCE."""
    fields_sql = ",\n        ".join(
        [_energy_field_sql()] + [_mass_field_sql(f) for f in NUTRIENT_FIELDS if f != "energy_kcal"]
    )
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT
                code,
                {fields_sql}
            FROM read_parquet('{raw_path}')
        ) TO '{out_path}' (FORMAT PARQUET)
        """
    )
    con.close()


def build(force: bool = False, raw_path: Path = OFF_PARQUET, out_path: Path = OFF_NUTRIENTS_PARQUET) -> None:
    """No-op if `out_path` already exists and `force=False` -- same lazy-build
    pattern off_text.py/profiling.py already use for other derived parquets."""
    if out_path.exists() and not force:
        log.info("Already built: %s", out_path)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flatten(str(raw_path).replace("'", "''"), str(out_path).replace("'", "''"))
    log.info("Built %s", out_path)
