"""Groq availability policy, independent of any credentials or live endpoints."""
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.analysis_fallback import AnalysisFallback
from app.core.cached_analyzer import CachedQueryAnalyzer
from app.core.llm_interface import GroqLLM, OpenAILLM
from app.core.llm_registry import LLMRegistry
from app.core.prompt_strategy import GroqPromptStrategy, OpenAIPromptStrategy
from app.core.streamlined_analyzer import QueryAnalysis, StreamlinedQueryAnalyzer


def clients(**options):
    primary = AsyncMock(analysis_identity="groq-test")
    backup = AsyncMock()
    backup.agenerate_structured_response.return_value = QueryAnalysis(natural_response=".")
    policy = AnalysisFallback(backup, **options)
    analyzer = StreamlinedQueryAnalyzer(backup, analysis_provider=primary, analysis_fallback=policy)
    return analyzer, primary.agenerate_structured_response, backup.agenerate_structured_response


class APIError(Exception):
    def __init__(self, status):
        super().__init__("sensitive body")
        self.status_code = status


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    APIError(401), APIError(404), APIError(429), APIError(503), TimeoutError(), ValueError("sensitive body"),
    None, QueryAnalysis(natural_response=".", is_search_query=False),
])
async def test_recover_once_with_same_context_and_no_raw_exception(error, caplog):
    analyzer, primary, backup = clients()
    primary.side_effect = [error]
    reply = await analyzer.aanalyze_query("¿Y la segunda?", {"recommended_strains": ["A", "B"]},
                                         explicit_language="es")
    assert reply.recovered and not reply.failure_reason and not reply.cache_hit
    assert reply.detected_language == "es" and "recovered" not in reply.model_dump()
    primary.assert_awaited_once()
    backup.assert_awaited_once_with(*primary.await_args.args)
    assert "sensitive body" not in caplog.text
    assert {"analysis_provider", "analysis_backup"} <= analyzer._timings.ms.keys()


@pytest.mark.asyncio
async def test_backup_uses_its_own_strategy_and_normalizes_output():
    backup = AsyncMock()
    backup.agenerate_structured_response.return_value = QueryAnalysis(natural_response=".", excluded_feelings=["hambre"])
    primary = AsyncMock()
    primary.agenerate_structured_response.side_effect = TimeoutError()
    analyzer = StreamlinedQueryAnalyzer(backup, analysis_provider=primary, prompt_strategy=GroqPromptStrategy(),
                                        analysis_fallback=AnalysisFallback(backup))
    expected = await StreamlinedQueryAnalyzer(backup).prepare_prompts("sin hambre", explicit_language="es")
    reply = await analyzer.aanalyze_query("sin hambre", explicit_language="es")
    assert reply.excluded_feelings == ["hungry"]
    assert primary.agenerate_structured_response.await_args.args[0] != expected[0]
    backup.agenerate_structured_response.assert_awaited_once_with(*expected, QueryAnalysis)


@pytest.mark.asyncio
async def test_backup_never_populates_groq_cache_and_success_uses_it():
    analyzer, primary, backup = clients()
    primary.side_effect = [APIError(503), QueryAnalysis(natural_response=".", confidence=.1)]
    cache = AsyncMock()
    cache.get_analysis.return_value = None
    cached = CachedQueryAnalyzer(analyzer, cache)
    assert (await cached.aanalyze_query("A")).recovered
    cache.set_analysis.assert_not_awaited()
    assert not (await cached.aanalyze_query("A")).recovered
    cache.set_analysis.assert_awaited_once()
    cache.get_analysis.return_value = cache.set_analysis.await_args.args[1]
    assert (await cached.aanalyze_query("A")).cache_hit
    assert primary.await_count == 2 and backup.await_count == 1


@pytest.mark.asyncio
async def test_timeout_cancels_primary_before_backup_and_shares_deadline():
    analyzer, primary, backup = clients(primary_seconds=.02, total_seconds=.12)
    cancelled = asyncio.Event()

    async def slow(*args):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    async def slow_backup(*args):
        assert cancelled.is_set()
        await asyncio.sleep(10)

    primary.side_effect = slow
    backup.side_effect = slow_backup
    reply = await asyncio.wait_for(analyzer.aanalyze_query("test"), 2)
    assert cancelled.is_set() and reply.failure_reason == "timeout"
    assert not reply.recovered and not reply.is_search_query
    primary.assert_awaited_once()
    backup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("query,lang", [
    ("How do the effects of the second and third differ?", "en"),
    ("¿En qué se diferencian la segunda y la tercera?", "es"),
])
async def test_missing_comparison_positions_are_retried_without_broadening_scope(query, lang):
    analyzer, primary, backup = clients()
    ctx = {"recommended_strains": ["A", "B (Hybrid, THC: 12%)", "C", "D"]}
    incomplete = QueryAnalysis(natural_response=".", is_follow_up=True, follow_up_intent={"action": "compare"})
    primary.return_value = incomplete
    backup.return_value = QueryAnalysis(natural_response=".", is_follow_up=True,
                                        follow_up_intent={"action": "compare", "strain_indices": [1, 2]})
    result = await analyzer.aanalyze_query(query, ctx, explicit_language=lang)
    assert result.recovered and result.follow_up_intent.strain_indices == [1, 2]
    backup.return_value = incomplete
    assert (await analyzer.aanalyze_query(query, ctx, explicit_language=lang)).failure_reason == "invalid_schema"
    primary.return_value = incomplete.model_copy(update={"specific_strain_names": ["B", "C"]})
    valid = await analyzer.aanalyze_query(query, ctx, explicit_language=lang)
    assert not valid.recovered and not valid.failure_reason and backup.await_count == 2


@pytest.mark.asyncio
async def test_failed_backup_releases_cooldown_for_next_turn():
    analyzer, primary, backup = clients()
    primary.side_effect = [APIError(429), QueryAnalysis(natural_response=".")]
    backup.side_effect = TimeoutError()
    assert (await analyzer.aanalyze_query("first")).failure_reason == "timeout"
    next_turn = await analyzer.aanalyze_query("next")
    assert not next_turn.failure_reason and not next_turn.recovered
    assert primary.await_count == 2 and backup.await_count == 1


@pytest.mark.asyncio
async def test_no_backup_after_slow_primary_cleanup():
    analyzer, primary, backup = clients(primary_seconds=.01, total_seconds=.03)

    async def slow_cleanup(*args):
        try:
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(.04)

    primary.side_effect = slow_cleanup
    result = await analyzer.aanalyze_query("query")
    assert result.failure_reason == "timeout"
    backup.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_never_becomes_a_backup_request():
    analyzer, primary, backup = clients()
    started = asyncio.Event()

    async def wait(*args):
        started.set()
        await asyncio.sleep(10)

    primary.side_effect = wait
    task = asyncio.create_task(analyzer.aanalyze_query("test"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    backup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status,failures,delay", [(429, 1, 30), (404, 1, 300), (503, 3, 30)])
async def test_worker_skips_failing_provider_until_cooldown_expires(monkeypatch, status, failures, delay):
    clock = Mock()
    clock.monotonic.return_value = 10
    monkeypatch.setattr("app.core.analysis_fallback.time", clock)
    analyzer, primary, backup = clients()
    primary.side_effect = [APIError(status)] * failures + [QueryAnalysis(natural_response=".")]
    for i in range(failures):
        assert (await analyzer.aanalyze_query(str(i))).recovered
    clock.monotonic.return_value = 10 + delay - 1
    assert (await analyzer.aanalyze_query("skip")).recovered
    assert primary.await_count == failures
    clock.monotonic.return_value += 1
    assert not (await analyzer.aanalyze_query("retry")).recovered
    assert primary.await_count == backup.await_count == failures + 1


@pytest.mark.parametrize("provider,enabled,expected", [
    ("openai", "true", False), ("groq", "false", False), ("groq", "true", True),
])
def test_registry_limits_fallback_to_live_groq(monkeypatch, provider, enabled, expected):
    monkeypatch.setenv("ANALYSIS_LLM_PROVIDER", provider)
    monkeypatch.setenv("GROQ_API_KEY", "synthetic")
    monkeypatch.setenv("GROQ_FALLBACK_TO_OPENAI", enabled)
    monkeypatch.setenv("GROQ_PRIMARY_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("ANALYSIS_TIMEOUT_SECONDS", "8")
    primary = Mock(strict_schema=True, analysis_model_name="openai/gpt-oss-120b")
    backup = Mock(spec=OpenAILLM)
    monkeypatch.setattr("app.core.llm_interface.GroqLLM", lambda key: primary)
    monkeypatch.setattr("app.core.llm_registry.get_llm", lambda: backup)
    registry = LLMRegistry()
    assert registry.get_analysis_provider() is (primary if provider == "groq" else backup)
    assert registry.get_response_provider() is backup
    assert isinstance(registry.get_prompt_strategy(), OpenAIPromptStrategy)
    policy = registry.get_analysis_fallback()
    assert bool(policy) == expected
    if expected:
        assert policy is registry.get_analysis_fallback() and policy.provider is backup
        assert (policy.primary_seconds, policy.total_seconds) == (2.5, 8)


def test_incomplete_or_extra_groq_fields_cannot_be_filled_from_defaults():
    reply = QueryAnalysis(natural_response=".", follow_up_intent={"action": "compare"})
    assert GroqLLM._validate_output(QueryAnalysis, reply.model_dump_json()) == reply
    for missing in ({"excluded_flavors": True}, {"follow_up_intent": {"strain_indices"}}):
        with pytest.raises(ValueError):
            GroqLLM._validate_output(QueryAnalysis, reply.model_dump_json(exclude=missing))
    with pytest.raises(ValueError):
        GroqLLM._validate_output(QueryAnalysis, reply.model_dump_json()[:-1] + ',"unexpected":1}')
