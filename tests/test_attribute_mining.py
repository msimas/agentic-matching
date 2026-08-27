import pandas as pd

from agentic_matching.attributes.agent_loop import _candidate_boolean_terms

# Synthetic block: 10 FNDDS rows, 10 catalog rows.
# "meat" appears in a meaningful minority on both sides.
# "beans" is the block's own canonical term. It appears in nearly all rows on both sides.
# "with" is a stopword.
# "rare" appears in only one row. This is below the accepted frequency band.
FNDDS_DESCRIPTIONS = [
    "Beans, black, with meat",
    "Beans, black, with meat",
    "Beans, black, canned",
    "Beans, pinto, canned",
    "Beans, pinto, dried",
    "Beans, kidney, dried",
    "Beans, kidney, plain",
    "Beans, navy, plain",
    "Beans, navy, plain",
    "Beans, rare, plain",
]
CATALOG_SEARCH_TEXT = [
    "beans with meat sauce",
    "beans with meat sauce",
    "beans canned black",
    "beans canned pinto",
    "beans dried pinto",
    "beans dried kidney",
    "beans plain kidney",
    "beans plain navy",
    "beans plain navy",
    "beans plain navy",
]


def _dfs():
    return (
        pd.DataFrame({"description": FNDDS_DESCRIPTIONS}),
        pd.DataFrame({"search_text": CATALOG_SEARCH_TEXT}),
    )


def test_finds_meaningful_split_term():
    fndds_df, catalog_df = _dfs()
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans")
    names = {t["term"] for t in terms}
    assert "meat" in names


def test_excludes_canonical_block_term():
    fndds_df, catalog_df = _dfs()
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans")
    names = {t["term"] for t in terms}
    assert "beans" not in names
    assert "bean" not in names


def test_excludes_near_universal_term():
    # "beans" is 100% on both sides. It would pass the frequency band.
    # Confirm the canonical-term exclusion still removes it.
    fndds_df, catalog_df = _dfs()
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans", max_frac=0.99)
    names = {t["term"] for t in terms}
    assert "beans" not in names


def test_excludes_rare_below_band():
    fndds_df, catalog_df = _dfs()
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans", min_frac=0.15)
    names = {t["term"] for t in terms}
    assert "rare" not in names  # 1/10 fndds rows, 0/10 catalog rows


def test_ranks_mutual_signal_above_one_sided_noise():
    # "meat" appears on both sides, so it is a mutual signal.
    # Add a one-sided term with higher combined frequency.
    # Confirm it does not outrank "meat".
    fndds = FNDDS_DESCRIPTIONS + ["Beans, sandwich, onesided"] * 4
    catalog = CATALOG_SEARCH_TEXT + ["beans plain navy"] * 4  # "onesided" does not appear on the catalog side
    fndds_df = pd.DataFrame({"description": fndds})
    catalog_df = pd.DataFrame({"search_text": catalog})
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans")
    order = [t["term"] for t in terms]
    assert order.index("meat") < order.index("onesided")


def test_result_capped_at_k():
    fndds_df, catalog_df = _dfs()
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans", k=2)
    assert len(terms) <= 2


def test_handles_missing_values():
    fndds_df = pd.DataFrame({"description": FNDDS_DESCRIPTIONS + [None, float("nan")]})
    catalog_df = pd.DataFrame({"search_text": CATALOG_SEARCH_TEXT + [None, float("nan")]})
    terms = _candidate_boolean_terms(fndds_df, catalog_df, "beans")
    assert isinstance(terms, list)
