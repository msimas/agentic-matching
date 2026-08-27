"""Build and train a per-block splink Linker (link_only, DuckDB backend).

Uses the block's FNDDS/catalog record subsets (data/blocks/) and its matching-attribute
set (attributes/generated/<block>/latest.json).

Both sides are projected to a common schema: unique_id, description, search_text,
and one column per attribute. This lets splink comparisons and blocking rules use
the same column names on both inputs.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

from agentic_matching.attributes.rules import compute_attribute_values
from agentic_matching.config import BLOCKS_DIR

log = logging.getLogger(__name__)


def load_block_frames(block_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fndds_path = BLOCKS_DIR / f"{block_name}_fndds.parquet"
    catalog_path = BLOCKS_DIR / f"{block_name}_catalog.parquet"
    return pd.read_parquet(fndds_path), pd.read_parquet(catalog_path)


def stringify(v: Any) -> Any:
    if isinstance(v, bool):
        return str(v)
    return v


def _drop_unobservable_attrs(
    attrs: list[dict[str, Any]], fndds_vals: dict[str, list[Any]], catalog_vals: dict[str, list[Any]]
) -> tuple[list[dict[str, Any]], dict[str, list[Any]], dict[str, list[Any]]]:
    """Drop any attribute whose computed value is None for every record on one side.

    Only a categorical attribute can trigger this. `rules.apply_attribute` always
    resolves a boolean attribute to True/False, never None. This happens when the LLM
    (or a hand-authored seed) gives every category real catalog_keywords but leaves
    every category's fndds_keywords empty, or the reverse. Verified case: the
    "breaded_vegetables" block's has_breaded_vegetable_tag had catalog_keywords like
    "en:breaded-products" but fndds_keywords: [] on both categories, so every FNDDS
    record's value was None.

    A column that is 100% null on one side can never form an observed "exact match"
    or "not equal" comparison level. Every pair falls into the uninformative "value is
    null" level instead, so splink's EM training has zero pairs to estimate that
    comparison's m/u from. It only logs "not fully trained", and predict() then falls
    back to defaults silently. That is a confusing failure to hit at predict time.
    Filtering the attribute out here, before it reaches splink, protects training on
    any block from a bad LLM-proposed or seed attribute.
    """
    kept: list[dict[str, Any]] = []
    kept_fndds_vals: dict[str, list[Any]] = {}
    kept_catalog_vals: dict[str, list[Any]] = {}
    for attr in attrs:
        name = attr["name"]
        fndds_all_null = all(v is None for v in fndds_vals[name])
        catalog_all_null = all(v is None for v in catalog_vals[name])
        if fndds_all_null or catalog_all_null:
            log.warning(
                "Dropping matching attribute '%s': entirely null on the %s side (no "
                "category's %s_keywords ever matched a record there), so it can never "
                "produce an observed comparison level and would otherwise break "
                "splink's EM training for it. Fix the attribute's %s_keywords, or drop "
                "it, in the generated attribute set if this recurs.",
                name,
                "fndds" if fndds_all_null else "catalog",
                "fndds" if fndds_all_null else "catalog",
                "fndds" if fndds_all_null else "catalog",
            )
            continue
        kept.append(attr)
        kept_fndds_vals[name] = fndds_vals[name]
        kept_catalog_vals[name] = catalog_vals[name]
    return kept, kept_fndds_vals, kept_catalog_vals


def prepare_frames(
    block_name: str, attrs: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    fndds_raw, catalog_raw = load_block_frames(block_name)

    fndds_vals = compute_attribute_values(attrs, fndds_raw["fndds_search_text"].tolist(), side="fndds")
    catalog_vals = compute_attribute_values(attrs, catalog_raw["search_text"].tolist(), side="catalog")
    attrs, fndds_vals, catalog_vals = _drop_unobservable_attrs(attrs, fndds_vals, catalog_vals)

    fndds_df = pd.DataFrame(
        {
            "unique_id": fndds_raw["fdc_id"].astype(str),
            "description": fndds_raw["description"],
            "search_text": fndds_raw["fndds_search_text"],
            **{name: [stringify(v) for v in vals] for name, vals in fndds_vals.items()},
        }
    )
    catalog_df = pd.DataFrame(
        {
            "unique_id": catalog_raw["code"].astype(str),
            "description": catalog_raw["product_name"],
            "search_text": catalog_raw["search_text"],
            **{name: [stringify(v) for v in vals] for name, vals in catalog_vals.items()},
        }
    )
    return fndds_df, catalog_df, attrs


def build_comparisons(attrs: list[dict[str, Any]]) -> list[Any]:
    """Build one ExactMatch comparison per matching attribute.

    Deliberately does not add a fuzzy `description` text-similarity comparison. A
    JaroWinklerAtThresholds comparison on raw FNDDS description vs. catalog product name
    used to be appended here. It was removed after it showed the same degeneracy
    (`collapsed` and `label_switching`) in nearly every trained round, across every
    block tested (beans, yogurt, breaded_vegetables). This is structural: FNDDS uses
    standardized USDA nomenclature ("BLACK BEANS") while the catalog side uses branded consumer
    names ("Trader Joe's Organic Black Beans, 15oz"), so raw full-string fuzzy
    similarity has little real correlation with whether two records match. Removing it
    also stops outer_loop.diagnose_blocking_problem from misdiagnosing that non-signal
    as a re-blockable problem. The `description` text column itself is unaffected --
    see build_linker's additional_columns_to_retain -- only its use as a splink
    comparison is gone.

    Raises ValueError if `attrs` is empty. Before `description` was removed, this could
    not happen, since it was an always-present comparison. Now, if every attribute gets
    dropped, `comparisons` can end up empty. An empty list makes splink generate SQL
    with a broken bayes-factor product term and fail with a cryptic SplinkException /
    DuckDB parser error, instead of a clear, immediate failure at the real problem.
    Callers (see run_linking_agent's per-round try/except) should catch this ValueError
    and stop that round/run gracefully rather than let the opaque splink crash
    propagate."""
    if not attrs:
        raise ValueError(
            "build_comparisons: no matching attributes to build a comparison from -- "
            "splink cannot train a model with zero comparisons. This block has no "
            "usable attributes (all were dropped as unobservable, or none were ever "
            "defined) -- fix the attribute set upstream rather than retry training as-is."
        )
    return [cl.ExactMatch(attr["name"]) for attr in attrs]


def build_blocking_rules(attrs: list[dict[str, Any]]) -> list[Any]:
    """Build splink's own internal blocking rules, on top of the category block already
    applied upstream. These keep pairwise comparison volume tractable. Block on the
    first categorical attribute if there is one, since that narrows a lot within-block.
    Also block on a short text prefix as a catch-all, so records without that attribute
    can still be compared."""
    categorical = [a["name"] for a in attrs if a["kind"] == "categorical"]
    rules = []
    if categorical:
        rules.append(block_on(categorical[0]))
    rules.append("substr(l.search_text, 1, 4) = substr(r.search_text, 1, 4)")
    return rules


def build_linker(
    block_name: str, attrs: list[dict[str, Any]], retain_intermediate_calculation_columns: bool = False
) -> tuple[Linker, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Return (linker, fndds_df, catalog_df, attrs).

    `attrs` is echoed back because prepare_frames may drop attributes that turned out
    to be unobservable on one side (see `_drop_unobservable_attrs`). Callers must call
    train() with this returned list, not the one they passed in. Otherwise
    splink_model.train()'s EM blocking will reference a comparison column that was
    never added to the settings or dataframes."""
    fndds_df, catalog_df, attrs = prepare_frames(block_name, attrs)
    settings = SettingsCreator(
        link_type="link_only",
        comparisons=build_comparisons(attrs),
        blocking_rules_to_generate_predictions=build_blocking_rules(attrs),
        # `description` is no longer a comparison (see build_comparisons' docstring).
        # splink only retains a column in predictions if it is used in a comparison or
        # listed here. Without this, description_l/description_r would disappear from
        # predictions, breaking every display/diagnostic consumer that reads them
        # (plausibility_report's top/bottom examples, holdout_error_examples,
        # evaluate.py's same_text_as_true_partner tagging). Retained for display only,
        # not compared.
        additional_columns_to_retain=["description"],
        # Intermediate per-comparison-level calculation columns are useful only for
        # manually inspecting a handful of pairs (e.g. linking/charts.py's waterfall
        # chart requires this to be True). Retaining them for every predicted pair
        # multiplies the width of the result table and was a major cause of this stage
        # exhausting memory on this project's block sizes, before the EM-blocking fix
        # in train() below. degeneracy_check.py and the main agent loop don't need
        # row-level columns, so this defaults to False for the production path.
        retain_intermediate_calculation_columns=retain_intermediate_calculation_columns,
    )
    linker = Linker(
        [fndds_df, catalog_df], settings, db_api=DuckDBAPI(), input_table_aliases=["fndds", "catalog"]
    )
    return linker, fndds_df, catalog_df, attrs


def linker_from_settings(fndds_df: pd.DataFrame, catalog_df: pd.DataFrame, settings: dict[str, Any]) -> Linker:
    """Build a Linker directly from an already-fully-specified settings dict.

    Use this for a trained model's exported settings, possibly adjusted (see
    nutrition_priors.apply_nutrition_priors), instead of building from an attrs list
    plus build_comparisons. This does not run or imply EM training; the caller is
    responsible for the settings already reflecting the trained/adjusted state they
    need. `evaluate._build_holdout_predictions` uses this same construction, for the
    same reason: scoring against a settings dict without retraining."""
    return Linker([fndds_df, catalog_df], settings, db_api=DuckDBAPI(), input_table_aliases=["fndds", "catalog"])


def train(linker: Linker, attrs: list[dict[str, Any]]) -> None:
    """Run two-pass EM training.

    Each pass blocks on a different attribute column, so every comparison gets an
    m-probability estimate from at least one pass. A comparison's m cannot be estimated
    in a pass that blocks on its own column. With 2+ attributes, the passes block on
    attrs[0] and attrs[-1]. `description` is no longer a comparison at all (see
    build_comparisons' docstring), so it is never a blocking column here.

    With exactly one attribute, blocking that attribute's own EM pass on itself is
    worse than leaving its m unestimated. Verified crash case: on the tiny
    breaded_vegetables block (~11 FNDDS x 59 catalog), the combined attribute-equality plus
    search-text-prefix condition matched zero comparison pairs. Splink treats zero
    pairs as a hard EMTrainingException, not a soft "untrained" outcome, and that took
    down the whole round. For this case, use the plain search-text-prefix rule
    (`prefix_rule`, no attribute constraint) instead. It is a much broader net, unlikely
    to produce zero pairs even on a tiny block, and it lets the sole attribute's own m
    get estimated.

    Every EM/u-estimation blocking rule that blocks on an attribute is combined (AND)
    with the search-text prefix condition. This stops a low-cardinality or skewed
    attribute from blowing up block size on its own. For example, a boolean attribute
    that is False for most records (common: is_greek, is_baby) would otherwise pair up
    every False-valued FNDDS record with every False-valued catalog record. At this
    project's block sizes (~1K FNDDS x ~100K catalog), that produces tens of millions of
    candidate pairs from a single blocking rule and can exhaust memory.
    """
    prefix_rule = "substr(l.search_text, 1, 4) = substr(r.search_text, 1, 4)"
    categorical = [a["name"] for a in attrs if a["kind"] == "categorical"]
    br_estimate = block_on(categorical[0]) if categorical else prefix_rule
    linker.training.estimate_probability_two_random_records_match([br_estimate], recall=0.7)
    linker.training.estimate_u_using_random_sampling(max_pairs=2e6)

    comparison_cols = [a["name"] for a in attrs]
    if len(comparison_cols) > 1:
        em_blocking_rules = [
            block_on(comparison_cols[0], "substr(l.search_text, 1, 4)"),
            block_on(comparison_cols[-1], "substr(l.search_text, 1, 4)"),
        ]
    elif len(comparison_cols) == 1:
        em_blocking_rules = [prefix_rule]
    else:
        em_blocking_rules = []
    for rule in em_blocking_rules:
        linker.training.estimate_parameters_using_expectation_maximisation(rule)


def normalize_prediction_sides(df: pd.DataFrame) -> pd.DataFrame:
    """Fix which physical side splink labels `_l` and which it labels `_r`.

    Splink assigns a link_only prediction's `_l`/`_r` suffix by sorting the two
    tables' `source_dataset` values ALPHABETICALLY. It does not use the order passed
    to `Linker(...)`. Every consumer in this codebase (splink_model, evaluate.py,
    agent_loop.py, charts.py) assumes `_l` is always the fndds side and `_r` is always
    the catalog side, matching `Linker([fndds_df, catalog_df], ...,
    input_table_aliases=["fndds", "catalog"])`'s argument order. That assumption held
    only by coincidence, back when the catalog side was named "off" ("fndds" < "off").
    Renaming it to "catalog" ("catalog" < "fndds") silently REVERSED which physical
    side splink calls `_l` vs `_r`, while every consumer kept assuming the old mapping.
    This caused a real, serious regression: production's `final_matches.csv` had its
    `fndds_id`/`catalog_code` columns populated with each other's values, and every
    holdout-eval score silently read as 0.0.

    This function is the ONE place that must track splink's actual alphabetical,
    table-name-dependent assignment. Call it immediately after every
    `predict().as_pandas_dataframe()` in this codebase. Everywhere else can then safely
    assume `_l`=fndds, `_r`=catalog, regardless of future side-naming or table-order
    changes. If this guard is ever removed, that assumption breaks silently again."""
    if "source_dataset_l" not in df.columns:
        return df  # Single-table or already-normalized frame; nothing to check.
    if df.empty or (df["source_dataset_l"] == "fndds").all():
        return df
    if not (df["source_dataset_l"] == "catalog").all():
        raise ValueError(
            f"normalize_prediction_sides: expected source_dataset_l to be uniformly "
            f"'fndds' or 'catalog', got {sorted(df['source_dataset_l'].unique())} -- "
            "mixed/unexpected values, refusing to guess which rows to swap."
        )
    l_cols = [c for c in df.columns if c.endswith("_l")]
    r_cols = [c[: -len("_l")] + "_r" for c in l_cols]
    swapped = df.copy()
    swapped[l_cols], swapped[r_cols] = df[r_cols].to_numpy(), df[l_cols].to_numpy()
    return swapped


def predict(linker: Linker, threshold: float = 0.5) -> pd.DataFrame:
    df = linker.inference.predict(threshold_match_probability=threshold).as_pandas_dataframe()
    return normalize_prediction_sides(df)
