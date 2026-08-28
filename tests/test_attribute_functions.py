from agentic_matching.attributes.rules import apply_attribute, compute_attribute_values
from agentic_matching.attributes.seed_rules import SEED_ATTRIBUTES

IS_GREEK = next(a for a in SEED_ATTRIBUTES["yogurt"] if a["name"] == "is_greek")
FAT_LEVEL = next(a for a in SEED_ATTRIBUTES["yogurt"] if a["name"] == "fat_level")


def test_boolean_attribute_true_on_fndds():
    assert apply_attribute(IS_GREEK, "Yogurt, Greek, plain, whole milk", "fndds") is True


def test_boolean_attribute_false_when_keyword_absent():
    assert apply_attribute(IS_GREEK, "Yogurt, plain, whole milk", "fndds") is False


def test_boolean_attribute_matches_catalog_side_synonym():
    assert apply_attribute(IS_GREEK, "Yaourt grec nature", "catalog") is True


def test_boolean_attribute_handles_none_text():
    assert apply_attribute(IS_GREEK, None, "fndds") is False


def test_categorical_attribute_picks_matching_category():
    assert apply_attribute(FAT_LEVEL, "Yogurt, nonfat, plain", "fndds") == "fat_free"


def test_categorical_attribute_no_match_returns_none():
    result = apply_attribute(FAT_LEVEL, "Yogurt with no fat-related keywords at all", "fndds")
    assert result is None


def test_unknown_kind_raises():
    bad_attr = {"kind": "mystery", "name": "x"}
    try:
        apply_attribute(bad_attr, "text", "fndds")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown attribute kind")


def test_compute_attribute_values_vectorizes_over_texts():
    texts = ["Greek yogurt, plain", "Whole milk yogurt", None]
    result = compute_attribute_values([IS_GREEK], texts, side="fndds")
    assert result["is_greek"] == [True, False, False]


# -- exclude_keywords ---------------------------------------------------------------

IS_FRESH = {
    "name": "is_fresh",
    "kind": "boolean",
    "fndds_keywords": ["fresh"],
    "catalog_keywords": ["fresh"],
    "fndds_exclude_keywords": ["frozen"],
    "catalog_exclude_keywords": ["frozen"],
}

SIZE_TIER = {
    "name": "size_tier",
    "kind": "categorical",
    "categories": {
        "small": {
            "fndds_keywords": ["mini"],
            "catalog_keywords": ["mini"],
            "fndds_exclude_keywords": ["mini fridge"],
            "catalog_exclude_keywords": ["mini fridge"],
        },
        "large": {"fndds_keywords": ["jumbo"], "catalog_keywords": ["jumbo"]},
    },
}


def test_boolean_exclude_keyword_suppresses_an_otherwise_matching_include():
    assert apply_attribute(IS_FRESH, "Fresh-frozen strawberries", "fndds") is False


def test_boolean_include_without_exclude_keyword_still_matches():
    assert apply_attribute(IS_FRESH, "Fresh strawberries", "fndds") is True


def test_boolean_exclude_keyword_absent_from_definition_has_no_effect():
    # IS_GREEK carries no exclude_keywords at all -- backward compatible, behaves
    # exactly as before this feature existed.
    assert apply_attribute(IS_GREEK, "Yogurt, Greek, plain, whole milk", "fndds") is True


def test_categorical_exclude_keyword_suppresses_only_that_category():
    # "small"'s include ("mini") matches, but so does its own exclude ("mini
    # fridge") -- suppressed. "large"'s include ("jumbo") isn't in the text at all,
    # so it doesn't match either; no fallback category exists, so the result is None.
    assert apply_attribute(SIZE_TIER, "Mini fridge pack", "fndds") is None


def test_categorical_include_without_exclude_keyword_still_matches():
    assert apply_attribute(SIZE_TIER, "Mini yogurt cups", "fndds") == "small"


# -- ordered/gapped keyword patterns -------------------------------------------------

IS_SWEET_RED_PEPPER = {
    "name": "is_sweet_red_pepper",
    "kind": "boolean",
    "fndds_keywords": ["pepper ... sweet ... red"],
    "catalog_keywords": ["pepper ... sweet ... red"],
}


def test_ordered_pattern_keyword_matches_terms_in_order_with_gaps():
    # TB-1952's own motivating example (p.10): both real-world orderings should match
    # one rule, not require a separate keyword per ordering.
    assert apply_attribute(IS_SWEET_RED_PEPPER, "PEPPER very SWEET cherry RED", "fndds") is True
    assert apply_attribute(IS_SWEET_RED_PEPPER, "PEPPER extra SWEET rosy RED", "fndds") is True


def test_ordered_pattern_keyword_does_not_match_reordered_text():
    assert apply_attribute(IS_SWEET_RED_PEPPER, "RED SWEET PEPPER", "fndds") is False


def test_ordered_pattern_keyword_does_not_match_incomplete_text():
    assert apply_attribute(IS_SWEET_RED_PEPPER, "SWEET RED onion", "fndds") is False


def test_yogurt_seed_is_plain_excludes_fruit_flavored_marketing_claim():
    # Real seed case (attributes/seed_rules.json): catalog_keywords' "natural" is a
    # marketing claim, not a flavor-absence claim -- "Natural Strawberry Yogurt"
    # should not register as plain. See seed_rules.py's docstring (motivated by
    # USDA/ERS technical bulletin TB-1952's "implicit alternatives" issue).
    is_plain = next(a for a in SEED_ATTRIBUTES["yogurt"] if a["name"] == "is_plain")
    assert apply_attribute(is_plain, "Natural Strawberry Yogurt", "catalog") is False
    assert apply_attribute(is_plain, "Natural Plain Yogurt", "catalog") is True
    assert apply_attribute(is_plain, "Yaourt nature", "catalog") is True
