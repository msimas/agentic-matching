import duckdb

from agentic_matching.calibration import _description_similarity_sql


def _similarity(text_a: str | None, text_b: str | None) -> float:
    con = duckdb.connect()
    sql = _description_similarity_sql("a", "b")
    row = con.execute(f"SELECT {sql} FROM (SELECT ? AS a, ? AS b)", [text_a, text_b]).fetchone()
    con.close()
    return row[0]


def test_identical_text_is_similarity_one():
    assert _similarity("Black Beans", "Black Beans") == 1.0


def test_case_insensitive():
    assert _similarity("BLACK BEANS", "black beans") == 1.0


def test_disjoint_text_is_similarity_zero():
    assert _similarity("Black Beans", "Vanilla Yogurt") == 0.0


def test_partial_overlap_is_between_zero_and_one():
    # {black, beans} vs {beans, low, sodium}: intersection is {beans}, union has 4
    # words, so similarity is 0.25.
    sim = _similarity("Black Beans", "Beans Low Sodium")
    assert 0.0 < sim < 1.0


def test_both_empty_is_zero_not_a_crash():
    # Real verified case: a NULL or empty catalog product name produces this input.
    # It scores as zero similarity (no signal), not undefined or NaN.
    assert _similarity(None, None) == 0.0
    assert _similarity("", "") == 0.0


def test_one_side_empty_is_zero():
    assert _similarity("Black Beans", None) == 0.0
    assert _similarity(None, "Black Beans") == 0.0


def test_word_order_does_not_matter():
    # Jaccard similarity is set-based, so word order does not matter, unlike Jaro-Winkler.
    assert _similarity("Beans Black Canned", "Canned Black Beans") == 1.0


def test_real_verified_case_cross_language_listing_scores_zero():
    # Real case found in this project's gold_pairs data: an English Branded
    # description vs. a French-language catalog product name for the same physical product.
    # A zero score here is expected and correct for a naive bag-of-words check.
    # This is exactly why description_similarity is a review signal, not an
    # auto-filter. See _DESCRIPTION_SIMILARITY_SQL's docstring in calibration.py.
    sim = _similarity(
        "DARE, BRETON, WHITE BEAN CRACKERS WITH SALT & PEPPER",
        "Craquelin haricots blancs avec sel et poivre",
    )
    assert sim == 0.0
