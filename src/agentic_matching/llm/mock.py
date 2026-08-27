"""Offline stand-in for the real Ollama-backed client, selected via `LLM_DEVICE=mock`.

The real LLM path (llm/server.py + llm/client.py) is fully implemented and is what
production runs should use; see README.md for install instructions. MockChatClient
implements the same `ChatClient` interface with deterministic, keyword-frequency-based
heuristics, so the blocking, attribute, and linking agent loops can be exercised,
tested, and demoed end-to-end without a running LLM server (e.g. where installing and
running Ollama isn't practical). It is intentionally simple and not a substitute for
real LLM reasoning; set `LLM_DEVICE` away from `mock` for real runs.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from typing import Any

from agentic_matching.blocking.rules import NEVER_USEFUL_KEYWORDS as _STOPWORDS
from agentic_matching.llm.client import ChatClient

log = logging.getLogger(__name__)

# _STOPWORDS (aliased from blocking/rules.py's NEVER_USEFUL_KEYWORDS -- one shared
# source of truth, also hard-enforced there on every proposed rule regardless of
# source) filters out plain function/connector words: these need no data, they are
# never useful keywords regardless of catalog frequency. Domain genericness beyond
# that (e.g. "protein", "rice", "black" each matching tens of thousands of unrelated
# catalog records) is NOT handled by a hand-curated list -- that was tried and turned into
# whack-a-mole, since some new generic word always slips through. Instead it's handled
# by `_reject_terms`, which reads the same `corpus_stats` (see profiling.py /
# llm/prompts.py) a real LLM would be shown, so this mock's judgment about what's "too
# generic" is grounded in the same real catalog data, not a hand-maintained list.

_TOKEN_RE = re.compile(r"[a-z]+")


def _doc_freq(texts: list[str], min_len: int = 4) -> Counter:
    counts: Counter[str] = Counter()
    for t in texts:
        if not t:
            continue
        for tok in {tok for tok in _TOKEN_RE.findall(t.lower()) if len(tok) >= min_len}:
            counts[tok] += 1
    return counts


def _reject_terms(corpus_stats: dict[str, Any] | None, side: str) -> set[str]:
    """Terms profiling.py flagged as catalog-wide common for `side` -- too generic to
    usefully narrow any block down on their own (see llm/prompts.py's
    corpus_stats/catalog_wide_common_terms docs)."""
    if not corpus_stats:
        return set()
    return {t["term"] for t in corpus_stats.get(side, {}).get("catalog_wide_common_terms", [])}


def _top_tokens(texts: list[str], reject: set[str], k: int = 6, min_len: int = 4) -> list[str]:
    counts = _doc_freq(texts, min_len=min_len)
    candidates = [tok for tok in counts if tok not in _STOPWORDS and tok not in reject]
    candidates.sort(key=lambda t: -counts[t])
    return candidates[:k]


def _matching_categories(category_options: list[dict[str, Any]], block: str, k: int = 5) -> list[str]:
    """Category values (from blocking/agent_loop.py's _category_options) whose own
    name contains the block's name, e.g. "Yogurt, regular" for block "yogurt". A
    simple substring check is enough here because these are short, clean,
    human-curated labels, unlike free text, so it doesn't need the genericity
    machinery keyword mining does."""
    block_singular = block[:-1] if block.endswith("s") else block
    needles = {block.lower(), block_singular.lower()}
    matches = [
        c["value"]
        for c in sorted(category_options, key=lambda c: -c["count"])
        if any(n in c["value"].lower() for n in needles)
    ]
    return matches[:k]


# Seed vocab for the in-scope blocks, used as a floor so the mock's proposals are
# reasonable even on the first round, before any text-mining has happened. No single
# word anchors "breaded_vegetables" well (see blocking/metrics.py's
# CANONICAL_BLOCK_TERMS docstring), so its seed lists several specific dish names
# instead.
_SEED_KEYWORDS = {
    "yogurt": ["yogurt", "yoghurt", "yogourt"],
    "beans": ["bean", "beans", "legume"],
    "breaded_vegetables": ["onion ring", "fried okra", "fried mushroom", "vegetable tempura", "pakora"],
}

# Categorical attributes requiring domain-synonym grouping (e.g. "garbanzo"/"chickpea"/
# "pois chiche" are all the same bean variety; "low sodium"/"no salt"/"sans sel" are all
# the same sodium tier). Recognizing that is exactly the kind of world-knowledge
# reasoning a real LLM should do better than frequency counting, so this mock keeps a
# small hand-curated exception for it, per from-scratch block (only "beans" today).
# Every *boolean* attribute, in contrast, is mined from the block's own data (see
# _mined_boolean_attributes) rather than hand-curated -- this is the part any new
# from-scratch block gets "for free" without someone writing it by hand.
_CATEGORICAL_EXCEPTIONS: dict[str, list[dict[str, Any]]] = {
    "beans": [
        {
            "name": "bean_type",
            "kind": "categorical",
            "description": "Variety of bean",
            "categories": {
                "black": {"fndds_keywords": ["black bean"], "catalog_keywords": ["black bean", "haricot noir"]},
                "pinto": {"fndds_keywords": ["pinto"], "catalog_keywords": ["pinto"]},
                "kidney": {"fndds_keywords": ["kidney"], "catalog_keywords": ["kidney"]},
                "navy": {"fndds_keywords": ["navy bean", "white bean"], "catalog_keywords": ["navy bean", "white bean"]},
                "garbanzo": {"fndds_keywords": ["garbanzo", "chickpea"], "catalog_keywords": ["garbanzo", "chickpea", "pois chiche"]},
                "lima": {"fndds_keywords": ["lima"], "catalog_keywords": ["lima"]},
                "refried": {"fndds_keywords": ["refried"], "catalog_keywords": ["refried", "refritos"]},
                "lentil": {"fndds_keywords": ["lentil"], "catalog_keywords": ["lentil", "lentille"]},
            },
        },
        {
            "name": "sodium_level",
            "kind": "categorical",
            "description": "Sodium content tier",
            "categories": {
                "low_sodium": {
                    "fndds_keywords": ["low sodium", "no salt", "reduced sodium"],
                    "catalog_keywords": ["low sodium", "no salt", "reduced sodium", "sans sel"],
                },
                "regular": {"fndds_keywords": [], "catalog_keywords": []},
            },
        },
    ],
}

_MAX_MINED_ATTRIBUTES = 6


def _mined_boolean_attributes(candidate_terms: list[dict[str, Any]], k: int = _MAX_MINED_ATTRIBUTES) -> list[dict[str, Any]]:
    """Turn the top `k` mined candidate terms (see
    attributes/agent_loop.py::_candidate_boolean_terms) into boolean attribute
    definitions. Uses the literal token, applied identically on both sides, since this
    mock has no way to recognize a cross-language synonym for it (see that function's
    docstring)."""
    attrs = []
    for c in candidate_terms[:k]:
        term = c["term"]
        attrs.append(
            {
                "name": f"has_{term}",
                "kind": "boolean",
                "description": f"Does the text mention '{term}'?",
                "fndds_keywords": [term],
                "catalog_keywords": [term],
            }
        )
    return attrs



class MockChatClient(ChatClient):
    def complete_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        # No real LLM call happens here, but logging the query this WOULD have been
        # sent as keeps LLM_DEVICE=mock and =ollama consistent in what shows up in the
        # console: switching backends shouldn't also silently change what's visible.
        # DEBUG, not INFO, matching llm/client.py's LLMClient (see its comment).
        log.debug("Mock LLM query (no real call made):\n----- system -----\n%s\n----- user -----\n%s", system, user)
        payload = json.loads(user)
        if "existing_items" in payload:
            response = self._blocking_keep_drop_response(payload)
        elif "kept_rule" in payload:
            response = self._blocking_new_items_response(payload)
        elif "fndds_sample_descriptions" in payload:
            response = self._blocking_response(payload)
        elif "to_define" in payload:
            response = self._definition_response(payload)
        elif "false_positives" in payload:
            response = self._gap_response(payload)
        elif "existing_attributes" in payload and "sample_candidate_pairs" not in payload:
            response = self._keep_drop_response(payload)
        elif "sample_candidate_pairs" in payload:
            response = self._attribute_response(payload)
        else:
            raise ValueError(f"MockChatClient: unrecognized prompt payload keys: {list(payload)}")
        log.debug("Mock LLM response:\n%s", json.dumps(response, indent=2, default=str))
        return response

    # -- blocking -----------------------------------------------------------------

    def _blocking_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        block = payload["block_name"]
        seed = _SEED_KEYWORDS.get(block, [block])
        corpus_stats = payload.get("corpus_stats")
        # Only the catalog side (~4.66M rows) carries real memory risk from an overly-broad
        # keyword. FNDDS (~5.4K rows total) doesn't need, and shouldn't get, the same
        # genericness bar; see profiling.generic_term_min_doc_count.
        fndds_mined = _top_tokens(payload.get("fndds_sample_descriptions", []), reject=set())
        catalog_mined = _top_tokens(
            payload.get("catalog_sample_product_names", []), reject=_reject_terms(corpus_stats, "catalog")
        )

        # Categories whose own (short, human-curated) name contains the block's name:
        # a structured membership signal, far more precise than keyword substring
        # matching against free text, and immune to the boilerplate-annotation problem
        # keywords have (see rules.py's module docstring). Doesn't use the withheld
        # calibration ground-truth term (CANONICAL_BLOCK_TERMS): block_name itself is
        # already given in every prompt regardless.
        category_options = payload.get("category_options") or {}
        fndds_categories = set(_matching_categories(category_options.get("fndds", []), block))
        catalog_categories = set(_matching_categories(category_options.get("catalog", []), block))

        prev = payload.get("previous_rule")
        metrics = payload.get("previous_round_metrics")
        # Carried forward unconditionally, not gated on `metrics` existing: a seed rule
        # (see blocking/seed_rules.py) or a prior round's own additions are already
        # known to be needed or useful, and this mock has no mechanism to propose them
        # on its own, so the only sensible default is "don't drop what's already
        # there." This matters most for round 0 *with* a seed rule but no metrics yet,
        # which the keyword-widening logic below (gated on `metrics`) doesn't
        # otherwise account for.
        fndds_exclude = (prev or {}).get("fndds", {}).get("exclude_keywords", [])
        catalog_exclude = (prev or {}).get("catalog", {}).get("exclude_keywords", [])
        fndds_categories |= set((prev or {}).get("fndds", {}).get("categories", []))
        catalog_categories |= set((prev or {}).get("catalog", {}).get("categories", []))
        seed_fndds_kw = set(seed) | set((prev or {}).get("fndds", {}).get("keywords", []))
        seed_catalog_kw = set(seed) | set((prev or {}).get("catalog", {}).get("keywords", []))

        # When a clean matching category exists, trust it and don't widen beyond the
        # seed vocabulary via speculative keyword mining. Mined candidates come from
        # real in-block sample text, but a word common there can *also* be common in
        # totally unrelated foods' own descriptions (e.g. "whole"/"fruit"/"plain" show
        # up in "whole wheat muffins", "fruit salad", "plain pretzels", not just
        # yogurt), and this mock cannot distinguish that from a genuinely block-
        # specific term the way a real LLM's world knowledge could. Verified: for
        # yogurt, seed+category alone gives 62 FNDDS records with zero false
        # positives, vs. 402 records (85% false positives) once "flavors"/"fruit"/
        # "plain"/"whole" get mined in on top. Falls back to mining when no matching
        # category was found (e.g. a block with no clean corresponding taxonomy entry).
        fndds_kw = sorted(seed_fndds_kw) if fndds_categories else sorted(seed_fndds_kw | set(fndds_mined))
        catalog_kw = sorted(seed_catalog_kw) if catalog_categories else sorted(seed_catalog_kw | set(catalog_mined))
        fndds_categories = sorted(fndds_categories)
        catalog_categories = sorted(catalog_categories)

        if prev and metrics:
            # Widen if pair completeness is low; otherwise keep stable (simulates
            # convergence so the bounded loop can stop early).
            pc = metrics.get("pair_completeness", 1.0)
            if pc < 0.9:
                fndds_kw = sorted(set(prev.get("fndds", {}).get("keywords", [])) | set(fndds_kw))
                catalog_kw = sorted(set(prev.get("catalog", {}).get("keywords", [])) | set(catalog_kw))
            else:
                fndds_kw = prev.get("fndds", {}).get("keywords", fndds_kw)
                catalog_kw = prev.get("catalog", {}).get("keywords", catalog_kw)
            fndds_categories = prev.get("fndds", {}).get("categories", fndds_categories)
            catalog_categories = prev.get("catalog", {}).get("categories", catalog_categories)

        return {
            "fndds": {"keywords": fndds_kw, "categories": fndds_categories, "exclude_keywords": fndds_exclude},
            "catalog": {"keywords": catalog_kw, "categories": catalog_categories, "exclude_keywords": catalog_exclude},
            "rationale": (
                f"[mock] seed vocabulary + top frequent tokens mined from the '{block}' "
                "sample descriptions on each side, plus any on-topic category found "
                "among plausibly in-block records."
            ),
        }

    def _blocking_keep_drop_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        # This mock has no real judgment for which existing item to drop -- always
        # keep everything, mirroring the pre-decomposition mock's "carry forward
        # what's already there" behavior for exclude_keywords/categories (see
        # _blocking_response above). Widening/narrowing is entirely
        # _blocking_new_items_response's job below.
        existing_items = payload.get("existing_items") or []
        return {
            "decisions": [
                {"side": item["side"], "field": item["field"], "value": item["value"], "action": "keep", "reason": "[mock] no drop signal"}
                for item in existing_items
            ]
        }

    def _blocking_new_items_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        block = payload["block_name"]
        kept = payload.get("kept_rule") or {}
        corpus_stats = payload.get("corpus_stats")
        metrics = payload.get("previous_round_metrics")

        kept_fndds_kw = set(kept.get("fndds", {}).get("keywords", []))
        kept_catalog_kw = set(kept.get("catalog", {}).get("keywords", []))
        kept_fndds_cat = set(kept.get("fndds", {}).get("categories", []))
        kept_catalog_cat = set(kept.get("catalog", {}).get("categories", []))

        # New on-topic categories not already in kept_rule -- see _matching_categories'
        # docstring for why a short, human-curated category label needs no genericity
        # machinery the way free-text keyword mining does.
        category_options = payload.get("category_options") or {}
        fndds_new_categories = set(_matching_categories(category_options.get("fndds", []), block)) - kept_fndds_cat
        catalog_new_categories = set(_matching_categories(category_options.get("catalog", []), block)) - kept_catalog_cat

        # Only mine/widen keywords when pair completeness looks low (or there are no
        # metrics yet, e.g. round 0 with a seed) AND no on-topic category is already
        # trusted instead -- same "don't widen speculatively when a clean category
        # exists" reasoning _blocking_response used, and the same convergence
        # behavior: once pair_completeness is healthy, propose nothing new so the
        # loop can stabilize.
        pc = (metrics or {}).get("pair_completeness")
        fndds_new_kw: set[str] = set()
        catalog_new_kw: set[str] = set()
        if pc is None or pc < 0.9:
            if not (kept_fndds_cat | fndds_new_categories):
                fndds_new_kw = set(_top_tokens(payload.get("fndds_sample_descriptions", []), reject=set())) - kept_fndds_kw
            if not (kept_catalog_cat | catalog_new_categories):
                catalog_new_kw = (
                    set(_top_tokens(payload.get("catalog_sample_product_names", []), reject=_reject_terms(corpus_stats, "catalog")))
                    - kept_catalog_kw
                )

        return {
            "fndds": {"new_keywords": sorted(fndds_new_kw), "new_categories": sorted(fndds_new_categories), "new_exclude_keywords": []},
            "catalog": {"new_keywords": sorted(catalog_new_kw), "new_categories": sorted(catalog_new_categories), "new_exclude_keywords": []},
            "rationale": (
                f"[mock] proposed additions for '{block}' from sample-mined tokens and "
                "on-topic categories not already in the kept rule."
            ),
        }

    # -- attributes -----------------------------------------------------------------

    def _attribute_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        # "Propose from scratch" only: build_attribute_prompt no longer has a revision
        # case (see attributes/revision.py's decomposed flow, handled by
        # _keep_drop_response/_gap_response/_definition_response below instead). A
        # block WITH a hand-authored seed (see attributes/seed_rules.py) never reaches
        # this at all -- run_attribute_agent only calls build_attribute_prompt when
        # there's no existing/seed attribute set yet, so this always mines from the
        # block's own data and never returns a seed verbatim.
        block = payload["block_name"]
        categorical = _CATEGORICAL_EXCEPTIONS.get(block, [])
        mined = _mined_boolean_attributes(payload.get("candidate_terms") or [])
        return {
            "attributes": categorical + mined,
            "rationale": (
                f"[mock] {len(categorical)} hand-curated categorical attribute(s) + "
                f"{len(mined)} boolean attribute(s) mined from this block's own text."
            ),
        }

    def _keep_drop_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        existing = payload.get("existing_attributes") or []
        correlation_flags = payload.get("correlation_flags") or []
        # Same deterministic redundancy-resolution logic the old monolithic revision
        # mock used: drop the second attribute in each correlated pair, keep
        # everything else. This mock has no real judgment to apply beyond that.
        to_drop = {flag["attribute_b"] for flag in correlation_flags if "attribute_b" in flag}
        return {
            "decisions": [
                {
                    "name": a["name"],
                    "action": "drop" if a["name"] in to_drop else "keep",
                    "reason": (
                        "[mock] correlated with a more informative attribute"
                        if a["name"] in to_drop
                        else "[mock] no issues flagged"
                    ),
                }
                for a in existing
            ]
        }

    def _gap_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        # This mock has no real error-pattern-recognition heuristic. Unlike the
        # deterministic redundancy resolution above, "does a new attribute concept
        # exist that would fix these specific errors" isn't a mechanical decision, so
        # this always says no -- consistent with this mock's general approach of not
        # inventing signal it can't actually derive from the payload.
        return {"needed": False}

    def _definition_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Mines the same candidate-term pool _attribute_response uses for a
        # from-scratch proposal, capped and renamed to match each "to_define" entry
        # 1:1 (a redefinition keeps its existing name; a new-from-gap entry has none,
        # so one is synthesized).
        to_define = payload.get("to_define") or []
        mined = _mined_boolean_attributes(payload.get("candidate_terms") or [], k=len(to_define) or _MAX_MINED_ATTRIBUTES)
        block = payload.get("block_name", "block")
        attrs = []
        for i, entry in enumerate(to_define):
            name = entry.get("name")
            if i < len(mined):
                attr = dict(mined[i])
                attr["name"] = name or attr["name"]
            else:
                attr = {
                    "name": name or f"mock_new_attribute_{i}",
                    "kind": "boolean",
                    "description": f"[mock] placeholder for: {entry.get('reason', '')}",
                    "fndds_keywords": [block],
                    "catalog_keywords": [block],
                }
            attrs.append(attr)
        return {"attributes": attrs}
