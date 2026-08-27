"""Decomposed blocking-rule revision: two narrower LLM calls that replace the single
"revise the whole rule at once" call (llm/prompts.py's build_blocking_prompt, now used
only for the no-seed "propose from scratch" case).

  1. decide_keep_drop -- for each item already in the rule (every keyword, category,
     and exclude_keyword on both sides), decide keep or drop, and why.
  2. propose_new_items -- given the surviving (kept) rule, the block's samples,
     category_options, and corpus_stats, propose new keywords/categories/
     exclude_keywords to ADD. Always asked on a revision round (unlike attributes'
     identify_gap, which is skipped without error examples): a revision round always
     has metrics and category_options to act on, so there's no "nothing to reason
     from yet" case here.

Python then merges kept + new into the next round's rule (see revise_rule below).
There is no third "define" stage the way attributes/revision.py has: a blocking
rule's items are bare strings, not named attributes with a separate keyword-list
definition, so an item is either kept as-is or proposed verbatim by stage 2, never
redefined.

Motivation, grounded in this project's own agent-loop runs (see
attributes/revision.py's module docstring for the attribute-side cases this same
failure mode was first diagnosed from): a single big revision call can get some of
several simultaneous asks right and silently drop others -- e.g. adopting only a
handful of the many category_options offered, or dropping an exclude_keyword it was
never asked to touch. Narrowing what's asked per call, with Python doing the merge,
closes that gap here the same way it already does for attributes/linking.

Shared by blocking/agent_loop.py -- the only caller of the blocking loop today.
"""

from __future__ import annotations

import logging
from typing import Any

from agentic_matching.llm.prompts import build_blocking_keep_drop_prompt, build_blocking_new_items_prompt

log = logging.getLogger(__name__)

_SIDES = ("fndds", "catalog")
_FIELDS = ("keywords", "categories", "exclude_keywords")


def decide_keep_drop(
    client,
    block_name: str,
    existing_rule: dict[str, Any],
    metrics: dict[str, Any] | None,
    notes: str | None,
    linking_feedback: str | None,
    temperature: float,
) -> dict[tuple[str, str, str], str]:
    """Return {(side, field, value): "keep"|"drop"} for every item currently in
    existing_rule. An item the response doesn't mention, which shouldn't happen since
    the prompt asks for every one by value, defaults to "keep", the conservative
    choice -- an item is never silently dropped by omission. Makes no LLM call, and
    returns {}, if existing_rule has no items at all (nothing to decide)."""
    has_items = any(existing_rule.get(side, {}).get(field) for side in _SIDES for field in _FIELDS)
    if not has_items:
        return {}
    sys_p, user_p = build_blocking_keep_drop_prompt(block_name, existing_rule, metrics, notes, linking_feedback)
    response = client.complete_json(sys_p, user_p, temperature=temperature)
    decisions: dict[tuple[str, str, str], str] = {}
    for d in response.get("decisions", []) or []:
        side, field, value, action = d.get("side"), d.get("field"), d.get("value"), d.get("action")
        if side in _SIDES and field in _FIELDS and value and action in ("keep", "drop"):
            decisions[(side, field, value)] = action
    for side in _SIDES:
        for field in _FIELDS:
            for value in existing_rule.get(side, {}).get(field, []) or []:
                decisions.setdefault((side, field, value), "keep")
    return decisions


def _kept_rule(existing_rule: dict[str, Any], decisions: dict[tuple[str, str, str], str]) -> dict[str, Any]:
    return {
        side: {
            field: [v for v in existing_rule.get(side, {}).get(field, []) or [] if decisions.get((side, field, v)) != "drop"]
            for field in _FIELDS
        }
        for side in _SIDES
    }


def propose_new_items(
    client,
    block_name: str,
    kept_rule: dict[str, Any],
    fndds_samples: list[str],
    catalog_samples: list[str],
    metrics: dict[str, Any] | None,
    corpus_stats: dict[str, Any] | None,
    category_options: dict[str, Any] | None,
    notes: str | None,
    linking_feedback: str | None,
    temperature: float,
) -> dict[str, dict[str, list[str]]]:
    """Return {side: {field: [new values]}} -- items to ADD to kept_rule, already
    filtered to exclude anything that collides (case-insensitively) with an item
    already in kept_rule. This is a belt-and-suspenders guard, the same spirit as
    attributes/revision.py's define_attributes collision guard: the prompt already
    says "don't repeat kept_rule", this is the backstop for when the LLM does anyway."""
    sys_p, user_p = build_blocking_new_items_prompt(
        block_name, kept_rule, fndds_samples, catalog_samples, metrics, corpus_stats, category_options, notes, linking_feedback
    )
    response = client.complete_json(sys_p, user_p, temperature=temperature)
    new_items: dict[str, dict[str, list[str]]] = {side: {field: [] for field in _FIELDS} for side in _SIDES}
    for side in _SIDES:
        existing_lower = {field: {v.lower() for v in kept_rule.get(side, {}).get(field, []) or []} for field in _FIELDS}
        side_response = response.get(side, {}) or {}
        for field in _FIELDS:
            seen: set[str] = set()
            for value in side_response.get(f"new_{field}", []) or []:
                if not value or value.lower() in existing_lower[field] or value.lower() in seen:
                    continue
                seen.add(value.lower())
                new_items[side][field].append(value)
    return new_items


def revise_rule(
    client,
    block_name: str,
    existing_rule: dict[str, Any],
    fndds_samples: list[str],
    catalog_samples: list[str],
    metrics: dict[str, Any] | None,
    corpus_stats: dict[str, Any] | None,
    category_options: dict[str, Any] | None,
    notes: str | None,
    linking_feedback: str | None,
    temperature: float,
) -> tuple[dict[str, Any], str]:
    """Top-level orchestration of the two stages. Returns (rule, rationale).

    The decomposed flow does not produce one "rationale" string the way the old
    single-call prompt did, so one is synthesized here from the stage decisions, for
    the same artifact-logging purpose as revise_attributes' synthesized rationale
    (see attributes/revision.py)."""
    decisions = decide_keep_drop(client, block_name, existing_rule, metrics, notes, linking_feedback, temperature)
    kept = _kept_rule(existing_rule, decisions)
    new_items = propose_new_items(
        client, block_name, kept, fndds_samples, catalog_samples, metrics, corpus_stats, category_options, notes, linking_feedback, temperature
    )
    rule = {
        side: {field: kept[side][field] + new_items[side][field] for field in _FIELDS}
        for side in _SIDES
    }

    dropped = [f"{side}.{field}:{value}" for (side, field, value), action in decisions.items() if action == "drop"]
    added = [f"{side}.{field}:{value}" for side in _SIDES for field in _FIELDS for value in new_items[side][field]]
    rationale_parts = []
    if dropped:
        rationale_parts.append(f"dropped {dropped}")
    if added:
        rationale_parts.append(f"added {added}")
    rationale = "; ".join(rationale_parts) or "kept the rule unchanged"
    log.info("block '%s': decomposed blocking revision -- %s", block_name, rationale)
    return rule, rationale
