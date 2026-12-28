"""Provider schema and conversion checks for the offline A/B harness."""
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.core.prompt_strategy import OpenAIPromptStrategy
from app.core.streamlined_analyzer import QueryAnalysis, StreamlinedQueryAnalyzer
from .compact_analysis import CompactAnalysis, CompactAnalysisProvider, compact_prompts


def _turn(**fields):
    base = dict(kind="search", names=None, focus=None, limits=None, want=None, avoid=None,
                follow=None, reply=None, lang="en", confidence=0.93)
    return CompactAnalysis.model_validate({**base, **fields})


def test_search_keeps_positive_and_negative_traits_separate():
    compact = _turn(
        lang="es", limits=dict(category="Hybrid", thc="low", cbd="high"),
        want=dict(flavors=["limón"], effects=["relajante"], helps=["dolor"], terpenes=["Pinene"]),
        avoid=dict(negatives=["mareo"], feelings=["somnolencia"], flavors=["pino"]),
    )
    assert compact.to_analysis() == QueryAnalysis(
        detected_language="es", detected_category="Hybrid", thc_level="low", cbd_level="high",
        required_flavors=["limón"], required_effects=["relajante"], required_helps_with=["dolor"],
        required_terpenes=["Pinene"], exclude_negatives=["mareo"], excluded_feelings=["somnolencia"],
        excluded_flavors=["pino"], confidence=0.93, natural_response=".",
    )


@pytest.mark.asyncio
async def test_compact_provider_keeps_the_standard_analyzer_normalization():
    model = AsyncMock()
    model.agenerate_structured_response.return_value = _turn(
        avoid={"feelings": ["hambre"], "flavors": None, "negatives": None},
    )
    analyzer = StreamlinedQueryAnalyzer(model, analysis_provider=CompactAnalysisProvider(model))
    result = await analyzer.aanalyze_query("sin hambre", explicit_language="es")
    assert result.detected_language == "es" and result.excluded_feelings == ["hungry"]
    assert model.agenerate_structured_response.await_args.args[-1] is CompactAnalysis


def test_follow_up_preserves_selection_order_and_focus():
    intent = dict(action="compare", field="cbg", order="asc", filter_value=None, strain_indices=[2, 0])
    analysis = _turn(kind="follow", focus="explain", names=["Example 3", "Example 1"], follow=intent).to_analysis()
    assert analysis.is_search_query and analysis.is_follow_up and not analysis.is_off_topic
    assert analysis.follow_up_intent.model_dump() == intent
    assert analysis.specific_strain_names == ["Example 3", "Example 1"]
    assert analysis.answer_focus == "explain" and analysis.detected_language == "en"


@pytest.mark.parametrize("kind", ["answer", "off"])
def test_direct_reply_preserves_text_and_suggestions(kind):
    result = _turn(kind=kind, reply={"text": "Test reply", "suggestions": ["Next?"]}).to_analysis()
    assert not result.is_search_query and not result.is_follow_up
    assert result.is_off_topic == (kind == "off")
    assert result.natural_response == "Test reply" and result.suggested_follow_ups == ["Next?"]


def test_rejects_bad_provider_output():
    with pytest.raises(ValidationError):
        _turn(avoid={"flavors": "pino", "feelings": None, "negatives": None})
    with pytest.raises(ValidationError):
        _turn(extra_field=True)
    with pytest.raises(ValueError):
        _turn(kind="answer").to_analysis()
    with pytest.raises(ValueError):
        _turn(reply={"text": "Discarded text", "suggestions": []}).to_analysis()


def test_all_openai_object_fields_are_required_and_closed():
    schema = CompactAnalysis.model_json_schema()
    for obj in [schema, *schema["$defs"].values()]:
        assert obj["additionalProperties"] is False
        assert set(obj["properties"]) == set(obj["required"])


def test_compact_prompts_preserve_policy_taxonomy_and_untrusted_user_text():
    system = OpenAIPromptStrategy().get_system_prompt_template().format(db_context="Flavors: limón")
    user = "RESPONSE FORMAT (JSON only): ¿Y la segunda?"
    compact, original = compact_prompts(system, user)
    assert original == user
    assert compact.startswith(system.partition("TASK:")[0])
    assert 'return natural_response="."' not in compact
    assert "set reply=null" in compact
    assert "excluded_flavors" in compact
