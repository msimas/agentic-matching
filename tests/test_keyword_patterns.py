from agentic_matching.keyword_patterns import is_ordered_pattern, ordered_pattern_regex


def test_is_ordered_pattern_true_when_separator_present():
    assert is_ordered_pattern("pepper ... sweet ... red") is True


def test_is_ordered_pattern_false_for_plain_keyword():
    assert is_ordered_pattern("pepper") is False


def test_ordered_pattern_regex_joins_escaped_lowercased_parts():
    assert ordered_pattern_regex("PEPPER ... Sweet ... red") == "pepper.*sweet.*red"


def test_ordered_pattern_regex_escapes_special_characters():
    # A part containing a regex metacharacter must not be interpreted as one.
    assert ordered_pattern_regex("a.b ... c") == r"a\.b.*c"


def test_ordered_pattern_regex_drops_empty_parts():
    # A stray leading/trailing separator shouldn't produce a `.*.*` matching anything.
    assert ordered_pattern_regex("... pepper ... sweet ...") == "pepper.*sweet"
