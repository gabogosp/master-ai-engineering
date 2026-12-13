import pytest

from app.multiagent.agents import confidence_signals
from app.multiagent.gate import apply_decision, review_reasons

KW = {"confidence_threshold": 0.6, "max_unbudgeted": 0}


def _state(**values):
    base = {
        "components": [{"name": "A"}, {"name": "B"}],
        "estimate": {"unbudgeted_components": []},
        "confidence": 1.0,
        "grounded_components": 2,
        "out_of_range": False,
    }
    return {**base, **values}


def test_a_reliable_estimate_does_not_pause():
    assert review_reasons(_state(), **KW) == []


def test_low_confidence_pauses():
    reasons = review_reasons(_state(confidence=0.4), **KW)
    assert len(reasons) == 1 and "0.40" in reasons[0]


def test_the_threshold_is_configurable():
    assert review_reasons(_state(confidence=0.7), confidence_threshold=0.8, max_unbudgeted=0)
    assert not review_reasons(_state(confidence=0.7), **KW)


def test_an_out_of_range_estimate_pauses():
    assert "outside the range" in review_reasons(_state(out_of_range=True), **KW)[0]


def test_a_component_without_precedent_pauses_and_is_named():
    state = _state(estimate={"unbudgeted_components": ["B"]}, grounded_components=1)
    reasons = review_reasons(state, **KW)
    assert len(reasons) == 1 and "1 component(s)" in reasons[0] and reasons[0].endswith(": B")


def test_the_tolerated_number_of_unbudgeted_components_is_configurable():
    state = _state(estimate={"unbudgeted_components": ["B"]})
    assert not review_reasons(state, confidence_threshold=0.6, max_unbudgeted=1)
    assert review_reasons(state, confidence_threshold=0.6, max_unbudgeted=0)


def test_several_conditions_are_all_reported():
    state = _state(confidence=0.1, out_of_range=True, estimate={"unbudgeted_components": ["A", "B"]})
    assert len(review_reasons(state, **KW)) == 3


def test_no_components_pauses():
    assert review_reasons({"components": [], "confidence": 0.0}, **KW)


def _estimate_state():
    return {
        "estimate": {
            "components": [
                {"name": "Core API", "hours": 100.0, "has_references": True},
                {"name": "SAP sync", "hours": 0.0, "has_references": False},
            ],
            "total_hours": 100.0,
        }
    }


def test_approve_keeps_the_estimate_and_validates():
    estimate, status, _ = apply_decision(_estimate_state(), {"decision": "approve"})
    assert status == "validated" and estimate["total_hours"] == 100.0


def test_adjust_overrides_hours_and_rederives_the_total():
    estimate, status, errors = apply_decision(
        _estimate_state(), {"decision": "adjust", "component_hours": {"  sap SYNC": 80}}
    )
    assert status == "validated" and errors == []
    sap = estimate["components"][1]
    assert sap["hours"] == 80.0 and sap["adjusted_by_human"] is True
    assert estimate["total_hours"] == 180.0
    assert "adjusted_by_human" not in estimate["components"][0]


def test_a_component_left_at_zero_hours_is_reported_after_approve_or_adjust():
    state = {
        "estimate": {
            "components": [
                {"name": "Core API", "hours": 100.0, "has_references": True},
                {"name": "SAP sync", "hours": 0.0, "has_references": False},
            ],
            "total_hours": 100.0,
        }
    }
    for decision in ({"decision": "approve"}, {"decision": "adjust", "component_hours": {"Core API": 90}}):
        _, status, errors = apply_decision(state, decision)
        assert status == "validated"
        assert errors == ["1 component(s) remain costed at 0 h after the review: SAP sync."]
    _, _, errors = apply_decision(state, {"decision": "adjust", "component_hours": {"SAP sync": 50}})
    assert errors == []


def test_adjust_reports_unknown_components():
    _, _, errors = apply_decision(_estimate_state(), {"decision": "adjust", "component_hours": {"Ghost": 5}})
    assert "The adjustment named an unknown component: 'ghost'." in errors


def test_reject_keeps_the_estimate_as_evidence():
    state = _estimate_state()
    estimate, status, _ = apply_decision(state, {"decision": "reject"})
    assert status == "rejected" and estimate == state["estimate"]


def _est(*grounded):
    return {"components": [{"has_references": g} for g in grounded]}


def test_confidence_is_the_grounded_share_minus_a_penalty_per_issue():
    clean = {"issues": []}
    assert confidence_signals(_est(True, True), clean)["confidence"] == 1.0
    # A component without reference lowers the share and leaves a hole in the total.
    missing = {"issues": [{"code": "no_reference"}]}
    assert confidence_signals(_est(True, False), missing)["confidence"] == 0.4
    outside = {"issues": [{"code": "outside_reference_range"}]}
    signals = confidence_signals(_est(True, True), outside)
    assert signals["confidence"] == pytest.approx(0.9) and signals["out_of_range"] is True
    assert confidence_signals({"components": []}, clean)["confidence"] == 0.0


def test_two_unbudgeted_components_out_of_six_are_enough_to_pause():
    estimate = _est(True, True, True, True, False, False)
    validation = {"issues": [{"code": "no_reference"}, {"code": "no_reference"}]}
    signals = confidence_signals(estimate, validation)
    assert signals["confidence"] == pytest.approx(0.47, abs=0.005)
    state = {"components": estimate["components"], "estimate": {"unbudgeted_components": ["E", "F"]}, **signals}
    assert len(review_reasons(state, **KW)) == 2
