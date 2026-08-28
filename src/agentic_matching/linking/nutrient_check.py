"""Independent nutrient-value cross-check for a round's actual deliverable
(final_matches, one best FNDDS record per catalog record). This is a second, wholly
separate quality signal from everything else this pipeline already computes: keyword
agreement (attribute_discriminative_power), correlation flags, and the calibration
holdout f1 are all text-derived, so all three can agree a match "looks right" while
the two sides' real nutrition facts disagree. Grounded in USDA/ERS's own linkage
methodology (see nutrients.py's module docstring for the TB-1952 citation): they ran
exactly this kind of cross-check as an independent QC layer on top of text matching.

v1 scope is reporting only -- this does not gate select_best_round or training (see
linking/agent_loop.py). It surfaces a new signal; using it to change what a round
scores or which round wins is a natural follow-up once the signal has been observed
on real runs, not something to build blind.

Split the same way evaluate.py's own checks are: a pure, dict-in/dict-out function
(`_pair_deviation`) testable without any real data, and a public wrapper
(`nutrient_deviation_report`) that takes already-loaded DataFrames. A third,
top-level convenience (`compute_nutrient_deviation`) handles the "is this data even
available, and if not, why" orchestration -- lazily building the two nutrient
parquets on first use, and returning `{"available": False, "reason": ...}` (never
raising) when the active CatalogSource has no nutrient data to offer, so a caller/
test that never touches this feature keeps working unmodified.
"""

from __future__ import annotations

import logging
from typing import Any

import duckdb
import pandas as pd

from agentic_matching.catalog_source import ACTIVE_CATALOG_SOURCE
from agentic_matching.config import FNDDS_NUTRIENTS_PARQUET
from agentic_matching.nutrients import NUTRIENT_FIELDS

log = logging.getLogger(__name__)

_EPSILON = 1e-6


def _pair_deviation(fndds_row: dict[str, Any], catalog_row: dict[str, Any]) -> dict[str, Any] | None:
    """Relative deviation between one matched pair's nutrient values, per field
    present (non-null) on BOTH sides. `abs(a - b) / max(a, b, epsilon)`: 0 means
    identical, larger means more different; naturally bounded to [0, 1) for two
    non-negative values (nutrient amounts always are), unlike a plain difference,
    which doesn't say anything about scale on its own (10g apart means something very
    different for a 12g-vs-22g comparison than a 200g-vs-210g one).

    Returns None, not a dict with an empty per_field, when no field is comparable on
    either side at all -- distinct from "compared and found identical" (which is a
    real, informative 0.0), this is "nothing to compare here," which the caller
    should exclude from n_pairs_scored rather than average in as a false 0."""
    per_field: dict[str, float] = {}
    for field in NUTRIENT_FIELDS:
        a, b = fndds_row.get(field), catalog_row.get(field)
        if a is None or b is None or pd.isna(a) or pd.isna(b):
            continue
        per_field[field] = abs(a - b) / max(a, b, _EPSILON)
    if not per_field:
        return None
    return {
        "fields_compared": sorted(per_field),
        "mean_deviation": sum(per_field.values()) / len(per_field),
        "per_field": per_field,
    }


def nutrient_deviation_report(
    final_matches: pd.DataFrame,
    fndds_nutrients: pd.DataFrame,
    catalog_nutrients: pd.DataFrame,
    high_deviation_threshold: float = 0.5,
    top_n: int = 5,
) -> dict[str, Any]:
    """Score every pair in `final_matches` (expects `unique_id_l`/`unique_id_r`, the
    same columns every other predictions frame in this project uses) against both
    nutrient tables (expects `fdc_id`/`code` index columns respectively, matching
    fndds_nutrients.py/off_nutrients.py's own output schema).

    Always returns `{"available": True, ...}` -- unlike compute_nutrient_deviation,
    this function assumes its caller already confirmed there's something to score;
    an empty `final_matches` or nutrient table just produces n_pairs_scored=0, not an
    `available: False` (that distinction -- "no nutrient data configured at all" vs.
    "nothing scored this round" -- belongs to the orchestration layer, not here)."""
    if final_matches.empty:
        return {"available": True, "n_pairs_scored": 0, "n_pairs_missing_nutrient_data": 0, "mean_deviation": None, "pct_high_deviation": None, "high_deviation_examples": []}

    # drop_duplicates before set_index, not just at the source (_read_matching_rows
    # already does this for the real-data path): a caller passing a table with a
    # duplicate id directly would otherwise make .loc[id] return a DataFrame instead
    # of a Series below, breaking .to_dict()'s expected shape. Defense in depth, not
    # trusting a single layer for something this cheap to double-check (same
    # philosophy define_attributes' collision guard uses elsewhere in this project).
    fndds_by_id = (
        fndds_nutrients.drop_duplicates(subset="fdc_id", keep="first").set_index("fdc_id")
        if "fdc_id" in fndds_nutrients.columns
        else fndds_nutrients
    )
    catalog_by_id = (
        catalog_nutrients.drop_duplicates(subset="code", keep="first").set_index("code")
        if "code" in catalog_nutrients.columns
        else catalog_nutrients
    )

    scored: list[dict[str, Any]] = []
    n_missing = 0
    for _, row in final_matches.iterrows():
        fndds_id, catalog_id = str(row["unique_id_l"]), str(row["unique_id_r"])
        if fndds_id not in fndds_by_id.index or catalog_id not in catalog_by_id.index:
            n_missing += 1
            continue
        deviation = _pair_deviation(fndds_by_id.loc[fndds_id].to_dict(), catalog_by_id.loc[catalog_id].to_dict())
        if deviation is None:
            n_missing += 1
            continue
        scored.append(
            {
                "unique_id_l": fndds_id,
                "unique_id_r": catalog_id,
                "description_l": row.get("description_l"),
                "description_r": row.get("description_r"),
                **deviation,
            }
        )

    if not scored:
        return {
            "available": True,
            "n_pairs_scored": 0,
            "n_pairs_missing_nutrient_data": n_missing,
            "mean_deviation": None,
            "pct_high_deviation": None,
            "high_deviation_examples": [],
        }

    mean_deviation = sum(s["mean_deviation"] for s in scored) / len(scored)
    n_high = sum(1 for s in scored if s["mean_deviation"] >= high_deviation_threshold)
    worst = sorted(scored, key=lambda s: -s["mean_deviation"])[:top_n]
    return {
        "available": True,
        "n_pairs_scored": len(scored),
        "n_pairs_missing_nutrient_data": n_missing,
        "mean_deviation": round(mean_deviation, 4),
        "pct_high_deviation": round(n_high / len(scored), 4),
        "high_deviation_examples": worst,
    }


def _read_matching_rows(parquet_path, id_col: str, ids: list[str], rename_id_to: str) -> pd.DataFrame:
    """Read only the rows whose (string-cast) `id_col` is in `ids` from `parquet_path`,
    via DuckDB's `= ANY(?)` predicate pushdown -- NOT `pd.read_parquet` the whole
    file. Verified this matters at this project's real scale: OFF's nutrient parquet
    is ~4.66M rows (~100MB); loading it whole into pandas every round, just to look up
    the handful of ids one round's final_matches actually needs, took minutes per
    round in a real end-to-end run. Bounded by len(ids), not the catalog's size,
    regardless of which catalog source is active."""
    if not ids:
        return pd.DataFrame(columns=[rename_id_to])
    con = duckdb.connect()
    df = con.execute(
        f"SELECT * FROM read_parquet(?) WHERE CAST({id_col} AS VARCHAR) = ANY(?)",
        [str(parquet_path), ids],
    ).df()
    con.close()
    if id_col != rename_id_to:
        df = df.rename(columns={id_col: rename_id_to})
    df[rename_id_to] = df[rename_id_to].astype(str)
    # OFF's own `code` column is not perfectly unique (verified: 60 duplicate codes
    # out of 4.66M rows in this project's real food.parquet) -- keep the first, same
    # deterministic tie-break every other duplicate-key spot in this project uses,
    # rather than letting a later .set_index/.loc lookup return multiple rows.
    return df.drop_duplicates(subset=rename_id_to, keep="first")


def compute_nutrient_deviation(final_matches: pd.DataFrame) -> dict[str, Any]:
    """Top-level entry point linking/agent_loop.py calls. Never raises: returns
    `{"available": False, "reason": "..."}` when the active CatalogSource has no
    nutrient data to offer, so a run against a catalog source that hasn't been wired
    up for this (or a test that never builds the nutrient parquets) keeps working
    exactly as before this feature existed."""
    if ACTIVE_CATALOG_SOURCE.nutrients_parquet is None or ACTIVE_CATALOG_SOURCE.flatten_nutrients_sql is None:
        return {"available": False, "reason": f"catalog source '{ACTIVE_CATALOG_SOURCE.name}' has no nutrient data configured"}

    from agentic_matching import fndds_nutrients as _fndds_nutrients_module

    _fndds_nutrients_module.build(force=False, out_path=FNDDS_NUTRIENTS_PARQUET)
    if ACTIVE_CATALOG_SOURCE.raw_parquet is None:
        return {"available": False, "reason": f"catalog source '{ACTIVE_CATALOG_SOURCE.name}' has no raw_parquet to build nutrient data from"}
    if not ACTIVE_CATALOG_SOURCE.nutrients_parquet.exists():
        ACTIVE_CATALOG_SOURCE.nutrients_parquet.parent.mkdir(parents=True, exist_ok=True)
        ACTIVE_CATALOG_SOURCE.flatten_nutrients_sql(
            str(ACTIVE_CATALOG_SOURCE.raw_parquet).replace("'", "''"),
            str(ACTIVE_CATALOG_SOURCE.nutrients_parquet).replace("'", "''"),
        )
        log.info("Built %s", ACTIVE_CATALOG_SOURCE.nutrients_parquet)

    if final_matches.empty:
        return nutrient_deviation_report(final_matches, pd.DataFrame(columns=["fdc_id"]), pd.DataFrame(columns=["code"]))

    fndds_ids = final_matches["unique_id_l"].astype(str).unique().tolist()
    catalog_ids = final_matches["unique_id_r"].astype(str).unique().tolist()
    fndds_nutrients = _read_matching_rows(FNDDS_NUTRIENTS_PARQUET, "fdc_id", fndds_ids, "fdc_id")
    catalog_nutrients = _read_matching_rows(
        ACTIVE_CATALOG_SOURCE.nutrients_parquet, ACTIVE_CATALOG_SOURCE.id_col, catalog_ids, "code"
    )
    return nutrient_deviation_report(final_matches, fndds_nutrients, catalog_nutrients)
