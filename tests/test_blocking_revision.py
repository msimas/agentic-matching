from agentic_matching.blocking.revision import decide_keep_drop, propose_new_items, revise_rule


class QueueClient:
    """Returns each queued response in order, one per complete_json call. Mirrors
    tests/test_revision.py's QueueClient (attribute-side decomposed revision)."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def complete_json(self, system, user, *, max_tokens=None, temperature=None):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        return self._responses.pop(0)


RULE = {
    "fndds": {"keywords": ["yogurt"], "categories": ["Yogurt, regular"], "exclude_keywords": ["drink"]},
    "catalog": {"keywords": ["yogurt"], "categories": ["en:yogurts"], "exclude_keywords": []},
}


# -- decide_keep_drop ---------------------------------------------------------------


def test_decide_keep_drop_empty_rule_makes_no_call():
    client = QueueClient([])
    empty_rule = {"fndds": {}, "catalog": {}}
    assert decide_keep_drop(client, "yogurt", empty_rule, None, None, None, 0.1) == {}
    assert client.calls == []


def test_decide_keep_drop_parses_actions():
    client = QueueClient(
        [
            {
                "decisions": [
                    {"side": "fndds", "field": "keywords", "value": "yogurt", "action": "keep"},
                    {"side": "fndds", "field": "exclude_keywords", "value": "drink", "action": "drop"},
                ]
            }
        ]
    )
    decisions = decide_keep_drop(client, "yogurt", RULE, None, None, None, 0.1)
    assert decisions[("fndds", "keywords", "yogurt")] == "keep"
    assert decisions[("fndds", "exclude_keywords", "drink")] == "drop"


def test_decide_keep_drop_defaults_unmentioned_to_keep():
    client = QueueClient([{"decisions": [{"side": "fndds", "field": "keywords", "value": "yogurt", "action": "drop"}]}])
    decisions = decide_keep_drop(client, "yogurt", RULE, None, None, None, 0.1)
    assert decisions[("fndds", "keywords", "yogurt")] == "drop"
    # Never mentioned, so the default is conservative.
    assert decisions[("catalog", "categories", "en:yogurts")] == "keep"


def test_decide_keep_drop_ignores_invalid_action_value():
    client = QueueClient([{"decisions": [{"side": "fndds", "field": "keywords", "value": "yogurt", "action": "delete"}]}])
    decisions = decide_keep_drop(client, "yogurt", RULE, None, None, None, 0.1)
    assert decisions[("fndds", "keywords", "yogurt")] == "keep"  # invalid action ignored, falls back to default


# -- propose_new_items ---------------------------------------------------------------


def test_propose_new_items_parses_additions():
    client = QueueClient(
        [
            {
                "fndds": {"new_keywords": ["greek yogurt"], "new_categories": [], "new_exclude_keywords": []},
                "catalog": {"new_keywords": [], "new_categories": [], "new_exclude_keywords": ["kefir"]},
            }
        ]
    )
    new_items = propose_new_items(client, "yogurt", RULE, [], [], None, None, None, None, None, 0.1)
    assert new_items["fndds"]["keywords"] == ["greek yogurt"]
    assert new_items["catalog"]["exclude_keywords"] == ["kefir"]
    assert new_items["fndds"]["categories"] == []


def test_propose_new_items_drops_collision_with_kept_rule():
    # Belt-and-suspenders guard: the LLM re-proposes something already in kept_rule
    # despite being told not to (case-insensitive match).
    client = QueueClient([{"fndds": {"new_keywords": ["Yogurt"], "new_categories": [], "new_exclude_keywords": []}, "catalog": {}}])
    new_items = propose_new_items(client, "yogurt", RULE, [], [], None, None, None, None, None, 0.1)
    assert new_items["fndds"]["keywords"] == []


def test_propose_new_items_dedupes_within_response():
    client = QueueClient([{"fndds": {"new_keywords": ["skyr", "skyr"], "new_categories": [], "new_exclude_keywords": []}, "catalog": {}}])
    new_items = propose_new_items(client, "yogurt", RULE, [], [], None, None, None, None, None, 0.1)
    assert new_items["fndds"]["keywords"] == ["skyr"]


# -- revise_rule (full orchestration) ------------------------------------------


def test_revise_rule_full_flow_keep_drop_and_new():
    client = QueueClient(
        [
            {
                "decisions": [
                    {"side": "fndds", "field": "keywords", "value": "yogurt", "action": "keep"},
                    {"side": "fndds", "field": "exclude_keywords", "value": "drink", "action": "drop"},
                ]
            },
            {
                "fndds": {"new_keywords": ["skyr"], "new_categories": [], "new_exclude_keywords": []},
                "catalog": {"new_keywords": [], "new_categories": [], "new_exclude_keywords": []},
            },
        ]
    )
    rule, rationale = revise_rule(client, "yogurt", RULE, [], [], None, None, None, None, None, 0.1)
    assert rule["fndds"]["keywords"] == ["yogurt", "skyr"]
    assert rule["fndds"]["exclude_keywords"] == []  # dropped
    assert rule["catalog"]["keywords"] == ["yogurt"]  # untouched, carried forward
    assert "dropped" in rationale
    assert "added" in rationale


def test_revise_rule_no_op_rationale_when_nothing_changes():
    client = QueueClient(
        [
            {
                "decisions": [
                    {"side": "fndds", "field": "keywords", "value": "yogurt", "action": "keep"},
                    {"side": "fndds", "field": "exclude_keywords", "value": "drink", "action": "keep"},
                ]
            },
            {"fndds": {"new_keywords": [], "new_categories": [], "new_exclude_keywords": []}, "catalog": {}},
        ]
    )
    rule, rationale = revise_rule(client, "yogurt", RULE, [], [], None, None, None, None, None, 0.1)
    assert rule == RULE
    assert rationale == "kept the rule unchanged"
