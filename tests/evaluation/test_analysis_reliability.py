"""Regression checks for the evaluation harness. No database or paid API calls."""
import json
from unittest.mock import AsyncMock

import pytest

from app.core.streamlined_analyzer import QueryAnalysis, StreamlinedQueryAnalyzer
from . import eval_analysis as evaluation


REFERENCE = json.loads(evaluation.TEST_CASES_PATH.read_text())["cases"]


@pytest.mark.asyncio
async def test_complete_outage_cannot_pass_reference_cases(tmp_path):
    llm = AsyncMock()
    llm.agenerate_structured_response.side_effect = TimeoutError("do not log this")
    analyzer = StreamlinedQueryAnalyzer(llm)
    results = [await evaluation.evaluate_case_direct(case, analyzer) for case in REFERENCE]
    report = evaluation.build_report(results, "groq")
    assert report.total == report.errors == llm.agenerate_structured_response.await_count == 63
    assert report.passed == report.failed == 0
    assert report.sources == {"fallback": 63}
    assert report.valid_latency == {"count": 0, "p50_ms": None, "p95_ms": None}
    target = tmp_path / "outage.json"
    evaluation.save_report(report, target)
    data = json.loads(target.read_text())
    assert data["pass_rate"] == 0
    assert {row["error"] for row in data["cases"]} == {"timeout"}


@pytest.mark.asyncio
async def test_wrong_off_topic_and_known_failures_count_against_score():
    analyzer = AsyncMock()
    analyzer.aanalyze_query.return_value = QueryAnalysis(
        natural_response="Hello", is_search_query=False, is_off_topic=False,
    )
    case = {"id": "test", "language": "es", "query": "synthetic",
            "expected": {"is_off_topic": True}, "groq_known_failure": True}
    cr = await evaluation.evaluate_case_direct(case, analyzer)
    report = evaluation.build_report([cr], "groq")
    assert not cr.passed
    assert report.failed == report.groq_known_failures == report.total == 1
    assert report.field_accuracy["is_off_topic"] == {"correct": 0, "total": 1}
    assert evaluation.build_report([cr], "openai").groq_known_failures == 0
    assert sum("is_off_topic" in c["expected"] for c in REFERENCE) == 9


def test_new_cases_are_opt_in_and_disjoint():
    extra = json.loads(evaluation.TEST_CASES_PATH.with_name("audit_cases.json").read_text())["cases"]
    assert len(extra) == 10
    assert len({c["id"] for c in REFERENCE + extra}) == 73


def test_replay_never_shares_sessions_between_transports_or_cases(monkeypatch):
    calls = []

    def fake(message, language, session_id, *, stream):
        calls.append((message, session_id, stream))
        return {"response": "ok", "session_id": session_id or str(len(calls)),
                "filters_applied": {}, "language": language}

    monkeypatch.setattr(evaluation, "send_query", fake)
    multi = [case for case in REFERENCE if case.get("session_context")]
    assert len(multi) == 13
    for case in multi:
        evaluation.evaluate_case(case, "both")
        first = case["session_context"]["conversation_history"][0]["query"]
        assert calls[-4:] == [
            (first, None, False), (case["query"], str(len(calls) - 3), False),
            (first, None, True), (case["query"], str(len(calls) - 1), True),
        ]


@pytest.mark.parametrize("data,expected", [
    ([{"type": "done"}], "short"),
    ([{"type": "response_chunk", "text": "long"}, {"type": "done"}], "long"),
    ([], None), ([{"type": "error"}], None),
])
def test_stream_recovers_metadata_and_rejects_partial_data(data, expected):
    events = [{"type": "metadata", "data": {"response": "short"}}] + data

    class Response:
        def iter_lines(self):
            return [("data: " + json.dumps(e)).encode() for e in events]

    result = evaluation._read_stream(Response())
    assert result.get("response") == expected
    assert bool(result.get("error")) == (expected is None)


def test_api_fallback_is_an_error_even_when_fields_match(monkeypatch):
    monkeypatch.setattr(evaluation, "send_query", lambda *a, **k: {
        "response": "ok", "is_fallback": True, "language": "es",
        "filters_applied": {"is_search_query": True}})
    result = evaluation.evaluate_case({"id": "x", "query": "x", "expected": {"is_search_query": True}})
    assert not result.passed and result.error == "analysis_fallback"


def test_api_compares_chosen_cards(monkeypatch):
    def send(*a, stream, **kw):
        return {"response": "ok", "recommended_strains": [{"name": "B" if stream else "A"}]}
    monkeypatch.setattr(evaluation, "send_query", send)
    result = evaluation.evaluate_case({"id": "test", "query": "x"}, mode="both")
    assert not result.passed
    assert result.field_results[0].field == "stream_parity"


def test_sse_generation_failure_after_valid_metadata_is_counted():
    class Response:
        def iter_lines(self):
            return [
                b'data: {"type":"metadata","data":{"is_fallback":false}}',
                b'data: {"type":"response_chunk","text":"Card facts"}',
                b'data: {"type":"done","warnings":["generation_unavailable"]}',
            ]
    result = evaluation._read_stream(Response())
    assert result["response"] == "Card facts"
    assert evaluation._response_error(result) == "generation_unavailable"


def test_api_checks_card_exclusions_even_when_filter_present(monkeypatch):
    def send(*args, **kwargs):
        return {"response": "ok", "language": "es", "filters_applied": {"excluded_feelings": ["Hungry"]},
                "recommended_strains": [{"id": 8, "feelings": [{"name": "Hambriento"}]}]}
    monkeypatch.setattr(evaluation, "send_query", send)
    result = evaluation.evaluate_case({
        "id": "test", "query": "sin hambre", "language": "es",
        "expected": {"excluded_feelings": ["hungry"]},
    })
    assert not result.passed and result.field_results[0].actual == [8]


def test_both_transports_run_even_when_first_fails(monkeypatch):
    called = []

    def replay(case, stream):
        called.append(stream)
        return {"error": "failed"} if not stream else {"response": "ok"}

    monkeypatch.setattr(evaluation, "replay_case", replay)
    result = evaluation.evaluate_case({"id": "test", "query": "query"}, "both")
    assert result.error == "failed" and called == [False, True]
