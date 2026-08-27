from agentic_matching.attributes.revision import (
    ask_with_followup,
    decide_keep_drop,
    define_attributes,
    identify_gap,
    revise_attributes,
)


class QueueClient:
    """Returns each queued response in order, one per complete_json call. This lets
    a test script exactly what the LLM says at each call a decomposed revision
    makes: three calls normally, or more if there is a follow-up."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def complete_json(self, system, user, *, max_tokens=None, temperature=None):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        return self._responses.pop(0)


ATTR_A = {"name": "beans_bean_type", "kind": "categorical", "description": "type", "categories": {"kidney": {"fndds_keywords": ["kidney"], "catalog_keywords": ["kidney"]}}}
ATTR_B = {"name": "beans_contains_meat", "kind": "boolean", "description": "meat", "fndds_keywords": ["pork"], "catalog_keywords": ["pork"]}


# -- ask_with_followup -------------------------------------------------------------


def test_ask_with_followup_passthrough_when_no_followup_requested():
    client = QueueClient([{"decisions": []}])
    response = ask_with_followup(client, "sys", "user", 0.1, [], [])
    assert response == {"decisions": []}
    assert len(client.calls) == 1


def test_ask_with_followup_fulfills_and_reasks_once():
    client = QueueClient(
        [
            {"status": "need_more_info", "requested": [{"kind": "term_frequency", "term": "bacon"}]},
            {"decisions": [{"name": "x", "action": "keep"}]},
        ]
    )
    response = ask_with_followup(client, "sys", "user", 0.1, ["bacon beans"], [])
    assert response == {"decisions": [{"name": "x", "action": "keep"}]}
    assert len(client.calls) == 2
    assert "bacon" in client.calls[1]["user"]  # the answer is embedded in the follow-up prompt


def test_ask_with_followup_never_loops_beyond_one_followup():
    # Even if the second response is ALSO need_more_info, this does not ask a third time.
    client = QueueClient(
        [
            {"status": "need_more_info", "requested": [{"kind": "term_frequency", "term": "x"}]},
            {"status": "need_more_info", "requested": [{"kind": "term_frequency", "term": "y"}]},
        ]
    )
    response = ask_with_followup(client, "sys", "user", 0.1, [], [])
    assert response["status"] == "need_more_info"
    assert len(client.calls) == 2


# -- decide_keep_drop ---------------------------------------------------------------


def test_decide_keep_drop_empty_existing_makes_no_call():
    client = QueueClient([])
    assert decide_keep_drop(client, "beans", [], None, None, None, 0.1, [], []) == {}
    assert client.calls == []


def test_decide_keep_drop_parses_actions():
    client = QueueClient(
        [{"decisions": [{"name": "beans_bean_type", "action": "keep"}, {"name": "beans_contains_meat", "action": "drop"}]}]
    )
    decisions = decide_keep_drop(client, "beans", [ATTR_A, ATTR_B], None, None, None, 0.1, [], [])
    assert decisions == {"beans_bean_type": "keep", "beans_contains_meat": "drop"}


def test_decide_keep_drop_defaults_unmentioned_to_keep():
    client = QueueClient([{"decisions": [{"name": "beans_bean_type", "action": "drop"}]}])
    decisions = decide_keep_drop(client, "beans", [ATTR_A, ATTR_B], None, None, None, 0.1, [], [])
    assert decisions["beans_bean_type"] == "drop"
    assert decisions["beans_contains_meat"] == "keep"  # never mentioned, so the default is conservative


def test_decide_keep_drop_ignores_invalid_action_value():
    client = QueueClient([{"decisions": [{"name": "beans_bean_type", "action": "delete"}]}])
    decisions = decide_keep_drop(client, "beans", [ATTR_A], None, None, None, 0.1, [], [])
    assert decisions["beans_bean_type"] == "keep"  # invalid action is ignored, falls back to default


# -- identify_gap ---------------------------------------------------------------


def test_identify_gap_skipped_without_error_examples_no_llm_call():
    client = QueueClient([])
    assert identify_gap(client, "beans", None, [], None, 0.1, [], []) is None
    assert identify_gap(client, "beans", {"false_positives": [], "false_negatives": []}, [], None, 0.1, [], []) is None
    assert client.calls == []


def test_identify_gap_returns_concept_when_needed():
    client = QueueClient([{"needed": True, "concept": "contains molasses", "rationale": "..."}])
    error_examples = {"false_positives": [{"a": 1}], "false_negatives": []}
    concept = identify_gap(client, "beans", error_examples, [], None, 0.1, [], [])
    assert concept == "contains molasses"


def test_identify_gap_returns_none_when_not_needed():
    client = QueueClient([{"needed": False}])
    error_examples = {"false_positives": [{"a": 1}], "false_negatives": []}
    assert identify_gap(client, "beans", error_examples, [], None, 0.1, [], []) is None


def test_identify_gap_forwards_concept_history_into_the_prompt():
    client = QueueClient([{"needed": False}])
    error_examples = {"false_positives": [{"a": 1}], "false_negatives": []}
    concept_history = {
        "preparation method": [{"name": "beans_preparation", "definition": {"fndds_keywords": ["cooked"]}, "dropped_reason": "collapsed"}]
    }
    identify_gap(client, "beans", error_examples, [], None, 0.1, [], [], concept_history)
    assert "preparation method" in client.calls[0]["user"]
    assert "collapsed" in client.calls[0]["user"]


# -- define_attributes ---------------------------------------------------------------


def test_define_attributes_keep_only_makes_no_llm_call():
    client = QueueClient([])
    decisions = {"beans_bean_type": "keep", "beans_contains_meat": "keep"}
    result = define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, None, [], None, None, None, 0.1)
    assert result == [ATTR_A, ATTR_B]
    assert client.calls == []


def test_define_attributes_drop_omits_attribute():
    client = QueueClient([])
    decisions = {"beans_bean_type": "keep", "beans_contains_meat": "drop"}
    result = define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, None, [], None, None, None, 0.1)
    assert result == [ATTR_A]


def test_define_attributes_redefine_calls_llm_for_only_that_attribute():
    redefined = {"name": "beans_contains_meat", "kind": "boolean", "description": "meat v2", "fndds_keywords": ["pork", "bacon"], "catalog_keywords": ["pork", "bacon"]}
    client = QueueClient([{"attributes": [redefined]}])
    decisions = {"beans_bean_type": "keep", "beans_contains_meat": "redefine"}
    result = define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, None, [], None, None, None, 0.1)
    assert ATTR_A in result
    assert redefined in result
    assert len(client.calls) == 1
    # to_define mentions only the attribute actually being redefined.
    assert "beans_contains_meat" in client.calls[0]["user"]


def test_define_attributes_new_from_gap_concept():
    new_attr = {"name": "beans_has_molasses", "kind": "boolean", "description": "molasses", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    client = QueueClient([{"attributes": [new_attr]}])
    decisions = {"beans_bean_type": "keep"}
    result = define_attributes(client, "beans", [ATTR_A], decisions, "contains molasses", [], None, None, None, 0.1)
    assert ATTR_A in result
    assert new_attr in result


def test_define_attributes_attaches_prior_attempts_for_matching_concept():
    new_attr = {"name": "beans_has_molasses", "kind": "boolean", "description": "molasses", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    client = QueueClient([{"attributes": [new_attr]}])
    decisions = {"beans_bean_type": "keep"}
    concept_history = {
        "contains molasses": [{"name": "beans_sweetener", "definition": {"fndds_keywords": ["sweet"]}, "dropped_reason": "collapsed"}]
    }
    define_attributes(client, "beans", [ATTR_A], decisions, "contains molasses", [], None, None, None, 0.1, concept_history)
    assert "prior_attempts_for_this_concept" in client.calls[0]["user"]
    assert "beans_sweetener" in client.calls[0]["user"]


def test_define_attributes_no_prior_attempts_for_unrelated_concept():
    new_attr = {"name": "beans_has_molasses", "kind": "boolean", "description": "molasses", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    client = QueueClient([{"attributes": [new_attr]}])
    decisions = {"beans_bean_type": "keep"}
    concept_history = {"preparation method": [{"name": "beans_preparation", "definition": {}, "dropped_reason": "collapsed"}]}
    define_attributes(client, "beans", [ATTR_A], decisions, "contains molasses", [], None, None, None, 0.1, concept_history)
    assert "prior_attempts_for_this_concept" not in client.calls[0]["user"]


def test_define_attributes_malformed_definition_filtered_out():
    malformed = {"name": "beans_contains_meat", "kind": "boolean", "description": "broken", "fndds_keywords": [], "catalog_keywords": []}
    client = QueueClient([{"attributes": [malformed]}])
    decisions = {"beans_contains_meat": "redefine"}
    result = define_attributes(client, "beans", [ATTR_B], decisions, None, [], None, None, None, 0.1)
    assert result == []  # empty keyword lists mean filter_valid_attributes drops it


def test_define_attributes_gap_concept_name_collides_with_kept_attribute_is_dropped():
    # Verified real bug (beans, LLM_DEVICE=databricks): a gap concept's "new"
    # attribute came back named identically to a kept attribute. It had
    # near-duplicate content, unrelated to the actual gap. It used to survive into
    # the merged list unchecked, getting silently double-trained by splink.
    collision = {"name": "beans_contains_meat", "kind": "boolean", "description": "near-duplicate", "fndds_keywords": ["pork"], "catalog_keywords": ["pork"]}
    client = QueueClient([{"attributes": [collision]}])
    decisions = {"beans_bean_type": "keep", "beans_contains_meat": "keep"}
    result = define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, "specific bean type", [], None, None, None, 0.1)
    # The kept original survives. The colliding "new" definition is dropped, not duplicated.
    assert result == [ATTR_A, ATTR_B]


def test_define_attributes_gap_concept_can_reuse_a_redefined_names_attribute():
    # A redefinition is allowed to keep its own name. Only a collision with a KEPT,
    # unrelated attribute is the bug being guarded against.
    redefined = {"name": "beans_contains_meat", "kind": "boolean", "description": "meat v2", "fndds_keywords": ["pork", "bacon"], "catalog_keywords": ["pork", "bacon"]}
    client = QueueClient([{"attributes": [redefined]}])
    decisions = {"beans_bean_type": "keep", "beans_contains_meat": "redefine"}
    result = define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, None, [], None, None, None, 0.1)
    assert redefined in result
    assert ATTR_B not in result


def test_define_attributes_llm_duplicate_definitions_keeps_first():
    dup1 = {"name": "beans_has_molasses", "kind": "boolean", "description": "first", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    dup2 = {"name": "beans_has_molasses", "kind": "boolean", "description": "second", "fndds_keywords": ["treacle"], "catalog_keywords": ["treacle"]}
    client = QueueClient([{"attributes": [dup1, dup2]}])
    decisions = {"beans_bean_type": "keep"}
    result = define_attributes(client, "beans", [ATTR_A], decisions, "sweetener", [], None, None, None, 0.1)
    molasses_defs = [a for a in result if a["name"] == "beans_has_molasses"]
    assert molasses_defs == [dup1]


def test_define_attributes_passes_existing_names_to_prompt():
    new_attr = {"name": "beans_has_molasses", "kind": "boolean", "description": "molasses", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    client = QueueClient([{"attributes": [new_attr]}])
    decisions = {"beans_bean_type": "keep"}
    define_attributes(client, "beans", [ATTR_A, ATTR_B], decisions, "contains molasses", [], None, None, None, 0.1)
    assert "beans_contains_meat" in client.calls[0]["user"]  # existing_attribute_names reached the prompt


# -- revise_attributes (full orchestration) ------------------------------------------


def test_revise_attributes_full_flow_keep_and_new():
    new_attr = {"name": "beans_has_molasses", "kind": "boolean", "description": "molasses", "fndds_keywords": ["molasses"], "catalog_keywords": ["molasses"]}
    client = QueueClient(
        [
            {"decisions": [{"name": "beans_bean_type", "action": "keep"}]},  # stage 1
            {"needed": True, "concept": "contains molasses", "rationale": "..."},  # stage 2
            {"attributes": [new_attr]},  # stage 3
        ]
    )
    error_examples = {"false_positives": [{"a": 1}], "false_negatives": []}
    attrs, rationale, gap_concept = revise_attributes(
        client,
        "beans",
        [ATTR_A],
        correlation_flags=None,
        evaluation=None,
        error_examples=error_examples,
        sample_pairs=[],
        field_stats=None,
        candidate_terms=None,
        guidance=None,
        fndds_texts=[],
        catalog_texts=[],
        temperature=0.1,
    )
    assert ATTR_A in attrs
    assert new_attr in attrs
    assert "contains molasses" in rationale
    assert gap_concept == "contains molasses"


def test_revise_attributes_no_op_rationale_when_nothing_changes():
    client = QueueClient(
        [
            {"decisions": [{"name": "beans_bean_type", "action": "keep"}]},
            {"needed": False},
        ]
    )
    attrs, rationale, gap_concept = revise_attributes(
        client,
        "beans",
        [ATTR_A],
        correlation_flags=None,
        evaluation=None,
        error_examples={"false_positives": [{"a": 1}], "false_negatives": []},
        sample_pairs=[],
        field_stats=None,
        candidate_terms=None,
        guidance=None,
        fndds_texts=[],
        catalog_texts=[],
        temperature=0.1,
    )
    assert attrs == [ATTR_A]
    assert rationale == "kept the attribute set unchanged"
    assert gap_concept is None
