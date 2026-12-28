"""
Cached Query Analyzer — transparent caching decorator for StreamlinedQueryAnalyzer.

Caches QueryAnalysis results in Redis for identical queries (same text + language).
Only caches context-free queries (new searches). Follow-ups and context-dependent
queries always go to the LLM.
"""

import hashlib
import logging
import json
from typing import Any, Dict, List, Optional

from app.core.streamlined_analyzer import StreamlinedQueryAnalyzer, QueryAnalysis

logger = logging.getLogger(__name__)

_SCHEMA = json.dumps(QueryAnalysis.model_json_schema(), sort_keys=True)


class CachedQueryAnalyzer:
    """Transparent caching wrapper around StreamlinedQueryAnalyzer.

    Delegates all methods to the wrapped analyzer, adding Redis caching
    for aanalyze_query on context-free new searches.
    """

    def __init__(self, analyzer: StreamlinedQueryAnalyzer, cache_service):
        self._analyzer = analyzer
        self._cache = cache_service

    # -- Proxied attributes (so SmartRAGService can access them) --
    @property
    def llm(self):
        return self._analyzer.llm

    @property
    def context_builder(self):
        return self._analyzer.context_builder

    def _build_cache_key(self, prompts: tuple[str, str], language: str) -> str:
        # Hash the actual request. Punctuation, negation, numbers and context matter.
        material = json.dumps(
            [self._analyzer.analysis_identity, _SCHEMA, *prompts], sort_keys=True, default=str
        )
        digest = hashlib.sha256(material.encode()).hexdigest()
        return f"analysis:v3:{language}:{digest}"

    async def aanalyze_query(
        self,
        user_query: str,
        session_context: Optional[Dict[str, Any]] = None,
        found_strains: Optional[List[Dict[str, Any]]] = None,
        fallback_used: bool = False,
        explicit_language: Optional[str] = None,
    ) -> QueryAnalysis:
        language = explicit_language or "es"

        context = session_context or {}
        cache_key = prompts = None
        if not (context.get("conversation_history") or context.get("recommended_strains")
                or fallback_used or found_strains):
            prompts = await self._analyzer.prepare_prompts(
                user_query, session_context, found_strains, fallback_used, explicit_language
            )
            cache_key = self._build_cache_key(prompts, language)
            try:
                cached = await self._cache.get_analysis(cache_key)
                if cached is not None:
                    result = QueryAnalysis.model_validate(cached)
                    result._cache_hit = True
                    return result
            except Exception:
                logger.warning("Analysis cache read failed")

        result = await self._analyzer.aanalyze_query(
            user_query=user_query, session_context=session_context, found_strains=found_strains,
            fallback_used=fallback_used, explicit_language=explicit_language, prepared_prompts=prompts,
        )
        # The key identifies the primary provider. Never put a backup answer under it.
        if cache_key and not result.failure_reason and not result.recovered:
            try:
                await self._cache.set_analysis(cache_key, result.model_dump())
            except Exception:
                logger.warning("Analysis cache write failed")
        return result

    # -- Pass-through methods (no caching needed) --

    def analyze_query(self, *args, **kwargs) -> QueryAnalysis:
        return self._analyzer.analyze_query(*args, **kwargs)

    def generate_response_only(self, *args, **kwargs) -> str:
        return self._analyzer.generate_response_only(*args, **kwargs)

    async def agenerate_response_only(self, *args, **kwargs) -> str:
        return await self._analyzer.agenerate_response_only(*args, **kwargs)

    def astream_response_only(self, *args, **kwargs):
        return self._analyzer.astream_response_only(*args, **kwargs)
