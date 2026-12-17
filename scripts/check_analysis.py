"""Opt-in synthetic check, bypassing fast routes, sessions and the analysis cache.

Run with python -m scripts.check_analysis. Exits nonzero on routing, schema,
availability or classification failure. Never include a provider error body.
"""
import asyncio
import json
import os
import sys
import time

from app.core.llm_interface import OpenAILLM
from app.core.llm_registry import get_llm_registry
from app.core.streamlined_analyzer import StreamlinedQueryAnalyzer, failure_reason


async def check(registry):
    expected = os.getenv("ANALYSIS_LLM_PROVIDER", "").lower() or "openai"
    expected_model = (os.getenv("GROQ_ANALYSIS_MODEL") or "openai/gpt-oss-120b"
                      if expected == "groq" else OpenAILLM.model_for("analysis"))
    provider, model = registry.analysis_target()
    report = {"provider": provider, "model": model}
    if expected not in {"openai", "groq"} or (provider, model) != (expected, expected_model):
        return {**report, "status": "unexpected_provider"}
    if os.getenv("ANALYSIS_ENABLED", "true").lower() not in {"1", "true", "yes", "on"}:
        return {**report, "status": "disabled"}
    analyzer = StreamlinedQueryAnalyzer(
        registry.get_default_llm(), analysis_provider=registry.get_analysis_provider(),
        prompt_strategy=registry.get_prompt_strategy(),
    )
    result = await analyzer.aanalyze_query(
        "Muéstrame variedades indica con alto THC", explicit_language="es"
    )
    if result.failure_reason:
        return {**report, "status": result.failure_reason}
    valid = (not result.cache_hit and result.detected_category == "Indica"
             and result.thc_level == "high" and result.is_search_query
             and not result.is_follow_up and not result.is_off_topic)
    return {**report, "status": "ok" if valid else "unexpected_fields"}


async def main():
    start = time.monotonic()
    try:
        report = await asyncio.wait_for(check(get_llm_registry()), timeout=15)
    except Exception as exc:
        report = {"status": failure_reason(exc)}
    report["duration_ms"] = round((time.monotonic() - start) * 1000)
    print(json.dumps(report), flush=True)
    return int(report["status"] != "ok")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
