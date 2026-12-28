"""Short queries use the same model and HTTP client without a tokenizer download."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiocache import SimpleMemoryCache
from langchain_openai import OpenAIEmbeddings

from app.core.cache import CacheService
from app.core.cached_embedding import CachedEmbeddingProvider
from app.core.llm_interface import OpenAILLM
from app.core.metrics import TurnTimings


@pytest.fixture
def embedding_client(monkeypatch):
    # Keep the actual LangChain dispatch. Replace network calls and tokenization.
    monkeypatch.setattr("langchain_openai.ChatOpenAI", MagicMock())
    tokenize = MagicMock(return_value=([], [[123]], [0], [1]))
    monkeypatch.setattr(OpenAIEmbeddings, "_tokenize", tokenize)

    def build():
        llm = OpenAILLM("synthetic-key")
        result = {"data": [{"embedding": [0.25, 0.75]}]}
        monkeypatch.setattr(llm.embeddings.async_client, "create", AsyncMock(return_value=result))
        monkeypatch.setattr(llm.embeddings.client, "create", MagicMock(return_value=result))
        return llm, tokenize

    return build


@pytest.mark.asyncio
async def test_short_and_long_inputs_share_transport_without_mutating_the_indexer(
    monkeypatch, embedding_client,
):
    monkeypatch.delenv("DIRECT_QUERY_EMBEDDINGS", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    llm, tokenize = embedding_client()
    short = ["¿Algo con limón?", "I need something to relax after work", "🍋" * 500]
    long = "x" * 501
    results = await asyncio.gather(*(llm.agenerate_embedding(t) for t in [*short, long]))
    assert results == [[0.25, 0.75]] * 4
    calls = llm.embeddings.async_client.create.await_args_list
    assert all(c.kwargs["model"] == "text-embedding-3-small" for c in calls)
    inputs = [c.kwargs["input"] for c in calls]
    assert all([t] in inputs for t in short) and [[123]] in inputs
    assert tokenize.call_count == 1 and tokenize.call_args.args[0] == [long]
    assert llm.generate_embedding(short[0]) == [0.25, 0.75]
    assert llm.embeddings.client.create.call_args.kwargs["input"] == [[123]]


@pytest.mark.asyncio
@pytest.mark.parametrize("model,enabled", [
    ("text-embedding-3-small", "false"), ("text-embedding-3-large", "true"),
])
async def test_other_models_and_rollback_keep_tokenization(monkeypatch, embedding_client, model, enabled):
    monkeypatch.setenv("EMBEDDING_MODEL", model)
    monkeypatch.setenv("DIRECT_QUERY_EMBEDDINGS", enabled)
    llm, tokenize = embedding_client()
    await llm.agenerate_embedding("citrus")
    tokenize.assert_called_once()
    assert llm.embeddings.async_client.create.call_args.kwargs["input"] == [[123]]


@pytest.mark.asyncio
async def test_cache_hit_skips_provider_and_preserves_exact_text_and_model(monkeypatch):
    cache = CacheService()
    cache.cache = SimpleMemoryCache()
    provider = AsyncMock()
    provider.agenerate_embedding.return_value = [0.25, 0.75]
    times = TurnTimings()
    client = CachedEmbeddingProvider(provider, cache, timings=times)
    monkeypatch.setenv("EMBEDDING_MODEL", "model-a")
    query = "Limón"
    assert await client.agenerate_embedding(query) == [0.25, 0.75]
    assert set(times.ms) == {"embedding_cache_read", "embedding_provider", "embedding_cache_write"}
    times.ms.clear()
    assert await client.agenerate_embedding(query) == [0.25, 0.75]
    assert set(times.ms) == {"embedding_cache_read"}
    provider.agenerate_embedding.assert_awaited_once_with(query)
    await client.agenerate_embedding("Limon")
    monkeypatch.setenv("EMBEDDING_MODEL", "model-b")
    await client.agenerate_embedding(query)
    assert provider.agenerate_embedding.await_count == 3


@pytest.mark.asyncio
async def test_optional_cache_timeout_preserves_answer_and_cancellation(monkeypatch):
    cache = CacheService()
    cache.cache = SimpleMemoryCache()
    started = asyncio.Event()

    async def stalled(*args, **kwargs):
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(cache.cache, "_get", stalled)
    monkeypatch.setattr(cache.cache, "_set", stalled)
    monkeypatch.setattr("app.core.cache._EMBEDDING_CACHE_TIMEOUT", 0.02)
    provider = AsyncMock()
    provider.agenerate_embedding.return_value = [1.0]
    client = CachedEmbeddingProvider(provider, cache)
    assert await asyncio.wait_for(client.agenerate_embedding("test"), 1) == [1.0]
    started.clear()
    task = asyncio.create_task(client.agenerate_embedding("cancel"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    provider.agenerate_embedding.assert_awaited_once_with("test")
