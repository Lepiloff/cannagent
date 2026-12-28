"""
Cached Embedding Provider — transparent caching decorator for any EmbeddingProvider.

Wraps an EmbeddingProvider and caches results in Redis via CacheService.
Eliminates duplicate inline cache logic from SmartRAGService.
"""

import logging
from typing import List

from app.core.llm_interface import EmbeddingProvider
from app.core.metrics import TurnTimings, record_embedding_request

logger = logging.getLogger(__name__)


class CachedEmbeddingProvider(EmbeddingProvider):
    """Transparent caching decorator for any EmbeddingProvider."""

    def __init__(self, provider: EmbeddingProvider, cache_service, *, timings=None):
        self._provider = provider
        self._cache = cache_service
        self._timings = timings or TurnTimings()

    def generate_embedding(self, text: str) -> List[float]:
        # Sync path has no cache (cache is async-only via aiocache)
        return self._provider.generate_embedding(text)

    async def agenerate_embedding(self, text: str) -> List[float]:
        cached = None
        try:
            with self._timings.stage("embedding_cache_read"):
                cached = await self._cache.get_embedding(text)
        except Exception as e:
            logger.warning("Embedding cache read failed (%s)", type(e).__name__)

        record_embedding_request(cache_hit=cached is not None)
        if cached is not None:
            return cached

        with self._timings.stage("embedding_provider"):
            embedding = await self._provider.agenerate_embedding(text)
        if embedding:
            try:
                with self._timings.stage("embedding_cache_write"):
                    await self._cache.set_embedding(text, embedding)
            except Exception as e:
                logger.warning("Embedding cache write failed (%s)", type(e).__name__)

        return embedding
