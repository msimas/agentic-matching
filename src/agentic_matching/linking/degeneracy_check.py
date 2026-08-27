"""Check a trained splink model's fitted m/u probabilities for known failure modes.

Checks for collapsed or label-switched solutions before trusting the model's
predictions. An SME still reviews the full match-weight chart; these heuristics catch
the clearest failure modes automatically:
  - label-switching: a "more agreement" comparison level should have a higher
    m_probability (P(that level | match)) than a "less agreement" level below it.
  - collapse: m_probability ~= u_probability for the exact-match level means the
    comparison carries no discriminating power.
  - degenerate global prior: probability_two_random_records_match pinned near 0 or 1.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from splink import Linker

log = logging.getLogger(__name__)

COLLAPSE_THRESHOLD = 0.02


def export_trained_settings(linker: Linker) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / "model.json")
        linker.misc.save_model_to_json(path, overwrite=True)
        import json

        return json.loads(Path(path).read_text())


def check_degeneracy(settings: dict[str, Any]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []

    p2r = settings.get("probability_two_random_records_match")
    if p2r is not None and (p2r < 1e-4 or p2r > 0.999):
        flags.append(
            {
                "kind": "degenerate_prior",
                "detail": f"probability_two_random_records_match={p2r:.6f} is pinned near 0 or 1",
            }
        )

    for comparison in settings.get("comparisons", []):
        col = comparison["output_column_name"]
        levels = [
            lvl
            for lvl in comparison["comparison_levels"]
            if lvl.get("m_probability") is not None and lvl.get("u_probability") is not None
        ]
        if not levels:
            flags.append({"kind": "untrained", "column": col, "detail": "no trained levels"})
            continue

        # Label-switching check: levels are listed most-agreement-first. m_probability
        # should not increase further down the list (toward less agreement).
        m_seq = [lvl["m_probability"] for lvl in levels]
        if any(m_seq[i] < m_seq[i + 1] - 1e-9 for i in range(len(m_seq) - 1)):
            flags.append(
                {
                    "kind": "label_switching",
                    "column": col,
                    "detail": f"m_probability not monotonically decreasing across levels: {m_seq}",
                }
            )

        # Collapse check: the top level (most agreement) should clearly separate m from u.
        top = levels[0]
        if abs(top["m_probability"] - top["u_probability"]) < COLLAPSE_THRESHOLD:
            flags.append(
                {
                    "kind": "collapsed",
                    "column": col,
                    "detail": (
                        f"top level m={top['m_probability']:.4f} u={top['u_probability']:.4f} "
                        "-- comparison has little discriminating power"
                    ),
                }
            )

    return flags


# Degeneracy-flag kinds that, when they land on a specific attribute's comparison, all
# mean the same thing: that attribute contributes no usable matching signal in this
# block. See degenerate_attribute_columns's docstring for why each one qualifies.
ATTRIBUTE_DEGENERACY_KINDS = frozenset({"collapsed", "label_switching", "untrained"})


def degenerate_attribute_columns(
    flags: list[dict[str, Any]],
    attr_names: set[str],
    kinds: frozenset[str] = ATTRIBUTE_DEGENERACY_KINDS,
) -> list[str]:
    """Return degeneracy flags on a specific attribute's comparison.

    This is an exact-membership check against `attr_names`, not a heuristic, because
    every comparison column is named after an attribute's own `name` (see
    splink_model.build_comparisons; every comparison in this codebase is now
    attribute-derived). A `description` text-similarity comparison used to also exist
    and was excluded by this same check, but was removed entirely after it showed the
    same degeneracy in nearly every trained round and re-blocking never fixed it --
    see build_comparisons' docstring. The attribute-vs-not distinction here still
    generalizes to any future non-attribute comparison.

    This distinction matters because a degenerate attribute comparison and a
    degenerate non-attribute comparison call for opposite fixes. The former means one
    derived attribute is not pulling its weight in this block; the fix is to drop or
    redefine it, not to touch blocking. A hypothetical future non-attribute comparison
    behaving the same way would instead point at blocking (see
    outer_loop.diagnose_blocking_problem): too little real variation in the candidate
    pairs for EM to estimate real parameters, not fixable by any attribute change.

    All three flag `kinds` mean "no usable signal" for an attribute comparison
    specifically, because every attribute comparison in this codebase is built via
    cl.ExactMatch (see build_comparisons), which always produces exactly two levels
    ("Exact match" / "All other comparisons") regardless of how many categories the
    attribute has:

      - "collapsed": m(exact) ~= u(exact). Agreeing on this attribute is no more
        likely among true matches than among random pairs. No signal.
      - "label_switching": with only two levels, this can only mean m(exact) <
        m(not-exact). True matches are LESS likely to agree on this attribute than to
        disagree. This is actively anti-correlated with matching, not merely
        uninformative -- arguably worse than "collapsed". Verified case: on the beans
        block, `beans_preparation_method` had agreement_rate_true_pairs=0.0 vs
        agreement_rate_decoy_pairs=0.002 across 4 rounds (see
        attribute_discriminative_power). True pairs never agreed on this attribute, so
        EM correctly learned exact-match as evidence against a match, and flagged
        label_switching every round because attribute revision never touched it.
      - "untrained": EM never got a usable estimate (no observed comparison levels).
        This is treated the same as "no usable signal", not given the benefit of the
        doubt.

    `kinds` is overridable. For example, outer_loop.diagnose_blocking_problem passes
    just `{"collapsed"}`, matching its own narrower scope. It defaults to all three for
    the proactive-drop use case in linking/agent_loop.py, which needs to catch every
    attribute-shaped degeneracy, not just one kind.
    """
    return [f["column"] for f in flags if f.get("kind") in kinds and f.get("column") in attr_names]
