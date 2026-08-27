"""Apply domain-knowledge weight adjustments on top of EM's own trained m/u.

This is pure post-processing on the already-exported trained_settings dict, the same
shape degeneracy_check.py and evaluate.py already operate on. EM trains completely
unmodified first, so every comparison gets a real, data-informed estimate. Only
afterward are specific comparisons' levels nudged, before the final prediction Linker
is built from the adjusted settings (see splink_model.linker_from_settings).

`apply_nutrition_priors`: attributes that track a nutritionally-significant ingredient
or dietary classification (meat/dairy/egg = nutrient-dense, sugar/molasses/honey/syrup
= calorie-dense, vegetarian/vegan/plant-based = dietary classification) have their
learned m/u blended TOWARD a strong domain prior. This is an interpolation, not a hard
override like fix_m_probability/fix_u_probability, which would bypass EM training
entirely. This kind of difference reliably means two products are nutritionally
different, more reliably than a small or unlucky calibration sample may capture.

Detection is name/description substring matching, not a per-block/per-attribute
registry. See classify_nutrition_significance's docstring for the tradeoff against
scanning keyword lists too.

This module used to also have `dampen_description_weight`, which shrank
`description`'s text-similarity comparison toward "no information" because it
repeatedly showed instability (label_switching and collapsed flags). It was removed
along with `description` itself as a splink comparison (see
splink_model.build_comparisons' docstring) -- damping a comparison that no longer
exists would be a silent no-op."""

from __future__ import annotations

import copy
import logging
from typing import Any

log = logging.getLogger(__name__)

# Not tied to any one block. Applies automatically to any attribute, in any block,
# whose name or description mentions one of these terms. A future block's
# LLM-proposed "contains_cheese" or "has_honey" attribute is covered without any
# per-block hand-tagging.
NUTRIENT_DENSE_TERMS = frozenset(
    {
        "meat", "beef", "pork", "poultry", "chicken", "turkey", "fish", "bacon",
        "sausage", "dairy", "milk", "cheese", "cream", "butter", "egg", "eggs",
        "fat", "lard", "whey"
    }
)
CALORIE_DENSE_TERMS = frozenset(
    {"sugar", "molasses", "honey", "syrup", "corn syrup", "brown sugar", "fried", "deep-fried", "fat"}
)
# "fried"/"deep-fried"/"fat" were briefly removed from this set after a real case:
# 'breaded_vegetables_vegetable_type' ("The specific vegetable being fried or
# breaded.") is a plain categorical identity attribute unrelated to calorie density.
# It got misclassified as calorie_dense purely because "fried" appeared in its
# description, which blended its strong EM-trained m (~0.9997) down toward
# CALORIE_DENSE_PRIOR enough that no pair ever crossed the 0.5 match threshold.
# Removing the terms was a blunt fix: it does nothing for the next accidental
# collision, and it throws away "fried" as a genuine calorie signal where it matters.
# The terms were reinstated once `_blend` (below) became strength-aware: it now
# leaves an already strongly-separated fit like vegetable_type's almost untouched
# regardless of classification, so the false-positive term match no longer matters.
# A genuinely weak or ambiguous fit (the real beans_contains_meat case this prior
# mechanism exists for) still gets pulled toward the prior as before. See `_blend`'s
# docstring for details.
#
# A product's vegetarian/vegan/plant-based status is the most totalizing
# nutrition-relevant distinction of the three groups here: it is a claim about the
# product's entire composition, not just one ingredient's presence (a vegan product
# cannot match anything containing meat/dairy/egg). See _GROUPS' ordering below for
# why this group is checked first.
DIETARY_CLASSIFICATION_TERMS = frozenset({"vegetarian", "vegan", "plant-based", "plant based"})

# (m_probability, u_probability) prior targets per group. Nutrient-dense ingredients
# (meat/dairy/egg) are treated as a more categorical, near-binary difference (a
# product either has real animal-protein/dairy content or it doesn't) than
# calorie-dense ones, where content is more often a matter of degree ("lightly
# sweetened" vs "unsweetened" is less clear-cut than "has bacon" vs "doesn't"). So the
# calorie-dense prior is deliberately weaker than the nutrient-dense one.
#
# These values were tuned against real data, not guessed. Was (0.93, 0.15) /
# (0.85, 0.25); pushed further apart to strengthen the nudge, which took
# beans_contains_meat from EM-only m=0.547 u=0.479 (near noise) to m=0.772 u=0.249, and
# raised the block's holdout f1 from 0.0066 to 0.0141. A further push to
# (0.995, 0.02)/(0.95, 0.08) with MAX_PRIOR_WEIGHT=0.25 was tried and reverted: it
# moved beans_contains_meat further but dropped the block's f1 to 0.0103. Past some
# point, overriding EM's own fit costs more than the stronger assertion is worth. If
# these numbers need revisiting, check this module's git history for the verification.
NUTRIENT_DENSE_PRIOR = (0.97, 0.06)
CALORIE_DENSE_PRIOR = (0.90, 0.15)
# At least as strong as NUTRIENT_DENSE_PRIOR: a vegetarian/vegan/plant-based claim
# covers the same ground as the nutrient-dense terms, and more, not a lesser version
# of them.
DIETARY_CLASSIFICATION_PRIOR = (0.98, 0.04)

# Group name -> (term set, prior target), in classification-priority order: checked
# top to bottom, first match wins. dietary_classification is checked before
# nutrient_dense on purpose. An attribute like "beans_is_vegetarian" ("Indicates if
# the product is vegetarian (contains no meat)") would otherwise match on "meat" and
# get misclassified as nutrient_dense instead of the more specific
# dietary_classification group. The three term sets do not currently overlap, but
# ordering by specificity is the correct default regardless. Keeping this as one
# ordered list, rather than three separate if-checks, also makes adding a fourth
# group later a one-line change.
_GROUPS: list[tuple[str, frozenset[str], tuple[float, float]]] = [
    ("dietary_classification", DIETARY_CLASSIFICATION_TERMS, DIETARY_CLASSIFICATION_PRIOR),
    ("nutrient_dense", NUTRIENT_DENSE_TERMS, NUTRIENT_DENSE_PRIOR),
    ("calorie_dense", CALORIE_DENSE_TERMS, CALORIE_DENSE_PRIOR),
]
PRIOR_BY_GROUP: dict[str, tuple[float, float]] = {name: prior for name, _, prior in _GROUPS}

# Sample-size blend weight (trust in EM's own estimate) scales linearly with observed
# true-pair count up to this cap. Below the cap, the prior increasingly dominates. The
# cap itself is below 1.0, not "full trust once past a threshold", because these
# categories are asserted to always carry some real nutrition significance that
# sample size alone should not fully override. Was 0.8, lowered for a stronger nudge:
# for a weak or ambiguous fit, regardless of true-pair count, the prior now always
# retains at least 55% influence via this path. (0.25 was also tried and reverted --
# see the prior-target comment above for the real-data verification of why.)
#
# This is a FLOOR on trusting the data, not a ceiling. See _blend's strength_weight, a
# second, independent path that can push the effective weight above this cap when the
# EM fit's own separation (m_data - u_data) already meets or exceeds what the prior
# itself asserts, regardless of sample size. The two paths measure different things:
# how much data went into the fit, vs. how confident the fit already is. The stronger
# signal wins -- see _blend's docstring for the real case this exists for.
PRIOR_CONFIDENCE_PAIRS = 200
MAX_PRIOR_WEIGHT = 0.45


def classify_nutrition_significance(attr: dict[str, Any]) -> str | None:
    """Return "dietary_classification", "nutrient_dense", "calorie_dense", or None.

    See _GROUPS for the term sets and why dietary_classification is checked first.

    Checks only the attribute's own `name` and `description`, not its
    fndds_keywords/catalog_keywords, or a categorical attribute's per-category keyword
    lists. Name and description are what the attribute is declared to represent, and
    what an SME reviewing artifacts actually reads, so this stays precise and
    auditable. Scanning keyword lists too would catch more real cases (e.g. a
    categorical attribute whose name doesn't mention meat but has a "ham-flavored"
    category), at the cost of false positives from incidental keywords unrelated to
    the attribute's purpose. This is deliberately the narrower, safer option; widen to
    keyword scanning only if a real missed case shows up."""
    text = f"{attr.get('name', '')} {attr.get('description', '')}".lower()
    for group, terms, _prior in _GROUPS:
        if any(term in text for term in terms):
            return group
    return None


def _blend(m_data: float, u_data: float, n_true_pairs: int, prior: tuple[float, float]) -> tuple[float, float]:
    """Combine two independent signals for how much to trust the EM-trained fit over
    the domain prior, and use whichever trusts the data MORE. This is a floor on the
    prior's influence, not an average of the two signals:

      - `sample_weight`: how much real calibration data went into this fit (see
        PRIOR_CONFIDENCE_PAIRS/MAX_PRIOR_WEIGHT's comment). Capped below 1.0
        deliberately: a nutrition-significant category is asserted to always carry
        some domain-prior influence, no matter how much calibration data backs it.
      - `strength_weight`: how much the fit already separates match from non-match
        (`m_data - u_data`) relative to how much separation the prior itself asserts
        (`prior_m - prior_u`). Not capped below 1.0: if the data's own fit is already
        at least as confidently separated as the prior would assert, there is nothing
        left for the prior to usefully correct, so it is let all the way to zero
        influence.

    This lets a genuinely nutrition-significant term (e.g. "fried") stay in the
    classifier's term list without dragging down an already strongly discriminative
    comparison that happens to match it on an incidental word. Verified case: on
    breaded_vegetables, 'breaded_vegetables_vegetable_type' matched "fried" and was
    classified calorie_dense, but its EM fit (m=0.9997, u=0.077, gap=0.923) already
    separates more confidently than CALORIE_DENSE_PRIOR asserts (gap=0.75). So
    strength_weight = 1.0, the prior contributes nothing, and the fit is returned
    essentially untouched, instead of being pulled down enough to suppress every match
    probability below the 0.5 threshold. A genuinely weak or ambiguous fit -- the real
    beans_contains_meat case this prior mechanism was built for (EM-only m=0.547,
    u=0.479, gap=0.068, far below NUTRIENT_DENSE_PRIOR's 0.91 gap) -- gets a near-zero
    strength_weight and falls back to the unchanged sample-size floor."""
    prior_m, prior_u = prior
    sample_weight = min(MAX_PRIOR_WEIGHT, n_true_pairs / PRIOR_CONFIDENCE_PAIRS) if PRIOR_CONFIDENCE_PAIRS else 0.0
    prior_gap = prior_m - prior_u
    data_gap = m_data - u_data
    strength_weight = min(1.0, max(0.0, data_gap / prior_gap)) if prior_gap > 0 else 0.0
    weight = max(sample_weight, strength_weight)
    m = weight * m_data + (1 - weight) * prior_m
    u = weight * u_data + (1 - weight) * prior_u
    return m, u


def apply_nutrition_priors(
    trained_settings: dict[str, Any],
    attrs: list[dict[str, Any]],
    discriminative_power: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return a new settings dict with nutrition-significant attributes' comparison
    levels blended toward their domain prior. `trained_settings` is deep-copied and
    never mutated. See this module's docstring for the full rationale.

    Every attribute comparison in this codebase has exactly 3 levels: null, exact
    match, else. See splink_model.build_comparisons, which always uses cl.ExactMatch
    for every attribute regardless of kind. This blends the exact-match level directly
    and recomputes "else" as its complement (1 - m, 1 - u), rather than blending it
    independently, so each level's m/u still sums to 1 across the comparison, as
    splink expects. A comparison without this shape (e.g. a multi-level
    JaroWinklerAtThresholds, or a future non-ExactMatch attribute comparison) is left
    untouched: this function only adjusts comparisons whose column name matches one of
    `attrs`, and `description` is never in that list.
    """
    n_true_by_attr = {d["attribute"]: d.get("n_true_pairs", 0) for d in discriminative_power}
    attr_by_name = {a["name"]: a for a in attrs}

    settings = copy.deepcopy(trained_settings)
    for comparison in settings.get("comparisons", []):
        name = comparison.get("output_column_name")
        attr = attr_by_name.get(name)
        if attr is None:
            continue
        group = classify_nutrition_significance(attr)
        if group is None:
            continue
        prior = PRIOR_BY_GROUP[group]
        levels = [lvl for lvl in comparison.get("comparison_levels", []) if not lvl.get("is_null_level")]
        if len(levels) != 2:
            log.warning(
                "Skipping nutrition-prior blend for '%s': expected a 2-level "
                "ExactMatch comparison, found %d non-null level(s).",
                name,
                len(levels),
            )
            continue
        exact_level, else_level = levels
        # EM does not always fully train every comparison every round: a column
        # blocked-on this round's EM pass, or too little data in a sparse round, is a
        # valid splink outcome, not an error. exact_level["m_probability"] can then be
        # missing or None. Verified crash case (beans block): beans_contains_meat went
        # untrained one round and this raised KeyError, taking down the whole round.
        # Treat "no EM estimate to blend with" the same as "no data": trust the prior
        # alone (n_true=0), rather than crash or silently skip the attribute.
        m_raw, u_raw = exact_level.get("m_probability"), exact_level.get("u_probability")
        untrained = m_raw is None or u_raw is None
        n_true = 0 if untrained else n_true_by_attr.get(name, 0)
        m_data = prior[0] if untrained else m_raw
        u_data = prior[1] if untrained else u_raw
        m, u = _blend(m_data, u_data, n_true, prior)
        log.info(
            "block attribute '%s' (%s): blending EM estimate (m=%s u=%s%s, n_true_pairs=%d) "
            "toward nutrition prior (m=%.2f u=%.2f) -> m=%.3f u=%.3f",
            name,
            group,
            m_raw,
            u_raw,
            " -- UNTRAINED this round, using the prior alone" if untrained else "",
            n_true,
            prior[0],
            prior[1],
            m,
            u,
        )
        exact_level["m_probability"], exact_level["u_probability"] = m, u
        else_level["m_probability"], else_level["u_probability"] = 1 - m, 1 - u
    return settings
