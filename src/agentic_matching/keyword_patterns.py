"""Shared keyword-pattern parsing for blocking/rules.py and attributes/rules.py.

Both modules' keyword lists (plain "contains this substring" strings) gain one
optional convention here: a keyword containing the literal separator "..." is an
ordered, gapped pattern instead of a plain substring -- "pepper ... sweet ... red"
matches text containing "pepper", then later "sweet", then later "red", in that
order, ignoring whatever is between them. A keyword without "..." is unaffected,
matched exactly as before.

Motivation, grounded in USDA/ERS's own real retail-to-nutrition-database linkage work
(technical bulletin TB-1952, p.10): a plain substring-only matcher needs almost as
many rules as there are food items, because the same set of descriptive words can
appear in many different orders. Their own example: "PEPPER very SWEET cherry RED"
and "PEPPER extra SWEET rosy RED" should both match one rule, not two (or a third for
"PEPPER garden fresh SWEET RED PEPPER", and so on). Their fix -- and this module's --
was letting the matcher express "these terms, in this order, gaps allowed" directly,
rather than enumerating every observed word ordering as a separate keyword.

This lives in neither blocking/rules.py nor attributes/rules.py specifically because
both need identical parsing/escaping logic (attributes/rules.py's own docstring
already calls itself "the attribute-stage counterpart to blocking/rules.py's blocking-
rule predicates") -- one shared place avoids the two counterparts drifting apart on
what "..." means.
"""

from __future__ import annotations

import re

_SEP = "..."


def is_ordered_pattern(keyword: str) -> bool:
    return _SEP in keyword


def ordered_pattern_regex(keyword: str) -> str:
    """Build a `.*`-joined, escaped regex from "term1 ... term2 ... term3". Suitable
    both for Python's `re` (attributes/rules.py) and DuckDB's `regexp_matches`
    (blocking/rules.py) -- the same regex dialect works for both. Parts that are
    empty after stripping (e.g. a stray leading/trailing "...") are dropped rather
    than producing a `.*.*` that would match anything. Lowercased, matching every
    other keyword check in this project, which always matches against already-
    lowercased text rather than relying on a regex engine's own case-insensitive
    flag (kept consistent across the Python `re` and DuckDB `regexp_matches` call
    sites, which don't share one case-insensitivity mechanism)."""
    parts = [p.strip().lower() for p in keyword.split(_SEP)]
    parts = [p for p in parts if p]
    return ".*".join(re.escape(p) for p in parts)
