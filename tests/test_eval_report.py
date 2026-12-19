import pytest

from evals.report import compare, summarize_run


def _row(i, passed=True, oos=False, cost=20000, rng=(10000, 30000), within=True, abstained=False, latency=1000):
    return {"id": i, "latency_ms": latency, "passed": passed, "expected_out_of_scope": oos,
            "expected_cost_range_eur": None if oos else list(rng), "total_cost_eur": cost,
            "within_range": None if oos else within, "abstained": abstained}


def test_summary_metrics():
    rows = [
        _row("a", cost=20000),                       # en el centro: error 0
        _row("b", cost=40000, within=False, passed=False),  # fuera: error 20000
        _row("c", oos=True, cost=0, abstained=True),
        {"id": "d", "error": "boom"},
    ]
    s = summarize_run(rows)
    # la fila que revienta cuenta como estimación fallida, no se descarta: 1 acierto de 3
    assert s["within_range_rate"] == pytest.approx(1 / 3)
    assert s["mean_absolute_error_eur"] == 10000
    assert s["abstention_correct"] is True
    assert s["execution_errors"] == 1
    assert s["mean_latency_ms"] == 1000 and s["p95_latency_ms"] == 1000


def test_abstention_wrong_when_the_system_invents_a_number():
    rows = [_row("a"), _row("c", oos=True, cost=50000, abstained=False)]
    assert summarize_run(rows)["abstention_correct"] is False


def test_no_cases_of_a_kind_gives_none_not_a_crash():
    s = summarize_run([_row("a")])
    assert s["abstention_correct"] is None
    assert summarize_run([])["within_range_rate"] is None


def test_compare_flags_a_drop_in_hit_rate_and_lost_abstention():
    before = {"within_range_rate": 0.9, "abstention_correct": True, "execution_errors": 0}
    after = {"within_range_rate": 0.6, "abstention_correct": False, "execution_errors": 1}
    assert len(compare(before, after)) == 3


def test_compare_tolerates_small_noise():
    before = {"within_range_rate": 0.9, "abstention_correct": True, "execution_errors": 0}
    assert compare(before, {**before, "within_range_rate": 0.85}) == []
