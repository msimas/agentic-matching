"""A blocking rule is a keyword-inclusion / keyword-exclusion predicate over a
side's text, AND'd with a structured-category membership predicate when the
rule specifies one (see llm/prompts.py's blocking schema). This module turns
a rule dict into SQL predicates and applies it against FNDDS / catalog.

Free-text keyword matching alone is fragile. FNDDS's `additional_description`
field is full of boilerplate variant annotations ("all flavors", "multigrain,
whole grain, whole wheat") shared across many unrelated food categories. Even
a keyword mined from clean description text (e.g. "fruit", "whole", "plain")
can independently occur in many other foods' descriptions too (fruit salad,
whole wheat muffins, plain pretzels). Both FNDDS (WWEIA food category) and
the catalog side (categories_tags) carry clean, human-curated categorical labels that
don't have this problem. A categorical membership check (exact match / tag
containment) is far more precise than a keyword guess when a relevant
category exists, so a rule can specify "categories" as a second membership
signal.

POC note: keywords and categories are AND'd (both must match when both are
given), not OR'd. This is deliberately strict, at the real cost of dropping
any record with no category tags at all (~60% of the catalog overall,
verified; category coverage this sparse is specific to the catalog's crowd-sourced
tagging). This project's target deployment is a proprietary retail catalog
(Circana, per PLAN.md), where product categorization is expected to be far
more complete and reliable than the catalog's. There, requiring both signals to
agree is a real precision win, not just a recall cost against a demo
dataset, so blocking rules are being developed toward that assumption now
rather than worked around for the catalog's specific sparsity. See README's "Known
constraints" section for the verified numbers this was checked against.
"""

from __future__ import annotations

from agentic_matching.catalog_source import ACTIVE_CATALOG_SOURCE
from agentic_matching.keyword_patterns import is_ordered_pattern, ordered_pattern_regex

from typing import Any, Literal

# Plain function/connector words. These can never legitimately define any block on
# their own -- there is no product category for which "with" or "the" is a
# meaningful signal -- so they are stripped from every proposed rule's keywords
# unconditionally, regardless of who proposed the rule. This is a hard,
# backend-agnostic safety net, not a suggestion. Verified case (real LLM,
# LLM_DEVICE=ollama, qwen3:1.7b, yogurt block): a revision added "with" as an
# FNDDS/catalog keyword, matching "chicken with gravy", "pasta with sauce", and
# grew the FNDDS block from 148 to 1,282 records, while the calibration-proxy
# metric it was scored against read as a meaningful improvement (recovering
# more Branded<->catalog gold pairs), giving the loop no signal to reject it.
# Unlike a genuinely risky but sometimes legitimate word (e.g. "plain", a real
# qualifier for some products), a bare connector word is never worth
# entertaining. This avoids the whack-a-mole problem a broader stopword list
# would cause (see llm/mock.py's history of trying and abandoning that for
# keyword mining specifically); this set is deliberately much smaller and
# uncontroversial.
NEVER_USEFUL_KEYWORDS = {
    "the", "and", "or", "of", "with", "a", "an", "in", "to", "for", "as", "is", "on",
    "not", "no", "ns", "nfs", "type", "milk", "from", "added", "fat", "other", "than",
}


def _keyword_clause_sql(text_col_lower: str, kw: str) -> str:
    """One keyword's SQL clause -- a plain LIKE substring check, or (see
    keyword_patterns.py's module docstring) a `regexp_matches` ordered/gapped-pattern
    check when `kw` contains "..."."""
    if is_ordered_pattern(kw):
        pattern = ordered_pattern_regex(kw).replace("'", "''")
        return f"regexp_matches({text_col_lower}, '{pattern}')"
    escaped = kw.lower().replace("'", "''")
    return f"{text_col_lower} LIKE '%{escaped}%'"


def _side_predicate_sql(
    side_rule: dict[str, Any],
    text_col: str,
    category_col: str | None = None,
    category_kind: Literal["exact", "array_contains"] = "exact",
) -> str:
    keywords = [k for k in side_rule.get("keywords", []) if k and k.strip().lower() not in NEVER_USEFUL_KEYWORDS]
    excludes = [k for k in side_rule.get("exclude_keywords", []) if k]
    categories = [c.replace("'", "''") for c in side_rule.get("categories", []) if c]

    # `keywords`/`excludes` are already lowercased above; `text_col` itself is not
    # assumed to be. Wrap it in lower() here, unconditionally, rather than trusting
    # every caller to pass an already-lowercased column. (The category clause below
    # already does this defensively; the keyword clause used not to.)
    #
    # Verified bug this fixes: blocking/agent_loop.py's materialize_block, and
    # metrics.py's block_sizes via fndds_predicate_sql's default text_col, both pass
    # the raw `description` column. DuckDB's LIKE is case-sensitive by default, so a
    # keyword like "fried mushrooms" against the raw "Fried mushrooms" matched zero
    # rows despite being a correct, intended match. This silently broke the
    # `breaded_vegetables` block specifically, since its real FNDDS descriptions are
    # short and keyword-first (e.g. "Fried mushrooms", "Sweet potato fries"),
    # capitalized at exactly the position every keyword needed to match. It went
    # unnoticed on blocks like `beans`, where a generic keyword ("bean") often
    # coincidentally appears already lowercase mid-description ("Black beans") even in
    # raw case, masking the bug. Confirmed directly: `description LIKE
    # '%fried mushrooms%'` -> 0 rows; `lower(description) LIKE '%fried mushrooms%'` ->
    # 1 row (the real match). This was doubly dangerous because the loop's own
    # optimization signal (metrics.pair_completeness) was never affected, since it
    # always passed an explicitly pre-lowercased column. The agent loop had no way to
    # notice its materialized output didn't match what it thought it was optimizing.
    text_col_lower = f"lower({text_col})"

    clauses = []
    if keywords:
        include = " OR ".join(_keyword_clause_sql(text_col_lower, kw) for kw in keywords)
        clauses.append(f"({include})")
    if categories and category_col:
        if category_kind == "array_contains":
            cat_sql = " OR ".join(f"list_contains({category_col}, '{c}')" for c in categories)
        else:
            cat_sql = " OR ".join(f"lower({category_col}) = '{c.lower()}'" for c in categories)
        clauses.append(f"({cat_sql})")
    if not clauses:
        return "FALSE"

    # AND, not OR. See this module's docstring ("POC note") for why: when both a
    # keyword and a category clause are present, a record must satisfy both to be
    # in-block. A record with no category value at all (NULL/empty categories_tags)
    # can never satisfy the category clause, so such a record is excluded outright
    # once a rule specifies categories, regardless of how well its text matches.
    # This is a deliberate, real recall cost on the catalog's sparse category data, accepted
    # for the precision win expected on a real deployment's more complete catalog.
    sql = "(" + " AND ".join(clauses) + ")"
    if excludes:
        exclude = " OR ".join(_keyword_clause_sql(text_col_lower, kw) for kw in excludes)
        sql = f"({sql} AND NOT ({exclude}))"
    return sql


def fndds_predicate_sql(
    rule: dict[str, Any],
    text_col: str = "description",
    category_col: str | None = "wweia_food_category_description",
) -> str:
    return _side_predicate_sql(rule.get("fndds", {}), text_col, category_col=category_col, category_kind="exact")


def catalog_predicate_sql(
    rule: dict[str, Any],
    text_col: str = ACTIVE_CATALOG_SOURCE.search_text_col,
    category_col: str | None = ACTIVE_CATALOG_SOURCE.category_col,
    category_kind: Literal["exact", "array_contains"] = ACTIVE_CATALOG_SOURCE.category_kind,
) -> str:
    return _side_predicate_sql(
        rule.get("catalog", {}), text_col, category_col=category_col, category_kind=category_kind
    )
