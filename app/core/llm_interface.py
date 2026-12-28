import asyncio
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Segregated interfaces (Interface Segregation Principle)
# Consumers should depend only on the capability they actually use.
# ---------------------------------------------------------------------------

class EmbeddingProvider(ABC):
    """Generate vector embeddings from text."""

    @abstractmethod
    def generate_embedding(self, text: str) -> List[float]:
        pass

    async def agenerate_embedding(self, text: str) -> List[float]:
        return await asyncio.to_thread(self.generate_embedding, text)


class AnalysisProvider(ABC):
    """Structured output generation for query analysis."""

    def generate_structured_response(
        self, system_prompt: str, user_prompt: str, output_schema: type
    ) -> Any:
        """Returns Pydantic model or raw string (fallback for MockLLM)."""
        return self.generate_response_with_system(system_prompt, user_prompt)

    async def agenerate_structured_response(
        self, system_prompt: str, user_prompt: str, output_schema: type
    ) -> Any:
        return await self.agenerate_response_with_system(system_prompt, user_prompt)

    def generate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        """System/user split for prompt caching. Default: concatenate."""
        raise NotImplementedError

    async def agenerate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.to_thread(self.generate_response_with_system, system_prompt, user_prompt)


class ResponseProvider(ABC):
    """Natural language response generation and streaming."""

    @abstractmethod
    def generate_response(self, prompt: str) -> str:
        pass

    async def agenerate_response(self, prompt: str) -> str:
        return await asyncio.to_thread(self.generate_response, prompt)

    async def astream_response(self, prompt: str) -> AsyncIterator[str]:
        result = await self.agenerate_response(prompt)
        yield result


# ---------------------------------------------------------------------------
# Composite interface (backward compatible)
# ---------------------------------------------------------------------------

class LLMInterface(EmbeddingProvider, AnalysisProvider, ResponseProvider):
    """Composite LLM interface — backward compatible.

    Implementations provide all three capabilities.
    New consumers should depend on the narrowest protocol they need:
    - VectorSearchService -> EmbeddingProvider
    - StreamlinedQueryAnalyzer -> AnalysisProvider + ResponseProvider
    """

    def generate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_response(f"{system_prompt}\n\n{user_prompt}")


class OpenAILLM(LLMInterface):
    """OpenAI implementation providing all three capabilities."""

    def __init__(self, api_key: str):
        from langchain_openai import OpenAIEmbeddings, ChatOpenAI

        self.embeddings = OpenAIEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            openai_api_key=api_key, max_retries=0, request_timeout=5,
        )
        # A shallow copy shares the HTTP clients without changing tokenization
        # for concurrent requests, long inputs or the document indexer.
        self._short_embeddings = self.embeddings
        if (self.embeddings.model == "text-embedding-3-small"
                and os.getenv("DIRECT_QUERY_EMBEDDINGS", "true").lower() in {"1", "true", "yes", "on"}):
            self._short_embeddings = self.embeddings.model_copy(update={"check_embedding_ctx_length": False})
        self.analysis_model_name = self.model_for("analysis")
        self.response_model_name = self.model_for("response")
        analysis_params = self._chat_params("analysis", self.analysis_model_name)
        self.analysis_identity = ("openai", self.analysis_model_name, analysis_params)
        self.analysis_model = ChatOpenAI(openai_api_key=api_key, **analysis_params)
        self.chat_model = ChatOpenAI(
            openai_api_key=api_key, **self._chat_params("response", self.response_model_name)
        )
        self._structured_cache = {}

    @staticmethod
    def model_for(role: str) -> str:
        # Keep the original variable as a compatibility fallback for existing deployments.
        return (os.getenv(f"OPENAI_{role.upper()}_MODEL")
                or os.getenv("OPENAI_AGENT_MODEL") or "gpt-6-luna")

    @staticmethod
    def _chat_params(role: str, model: str) -> dict:
        prefix = role.upper()
        analysis = role == "analysis"
        params = dict(
            model=model,
            max_tokens=int(os.getenv(f"{prefix}_MAX_TOKENS", "1024" if analysis else "300")),
            timeout=float(os.getenv(f"{prefix}_TIMEOUT_SECONDS", "8")),
            max_retries=0, store=False,
        )
        # Luna rejects non-default temperatures. Explicit None also suppresses
        # the temperature default injected by some versions of LangChain.
        effort = os.getenv(f"{prefix}_REASONING_EFFORT")
        if model.startswith("gpt-6-luna"):
            params.update(temperature=None, reasoning_effort=effort or "none")
        else:
            temp = os.getenv("ANALYSIS_TEMPERATURE" if analysis else "AGENT_TEMPERATURE")
            params["temperature"] = float(temp or ("0.2" if analysis else "0.7"))
            if effort:
                params["reasoning_effort"] = effort
        return params

    def generate_embedding(self, text: str) -> List[float]:
        """Генерация эмбеддинга через OpenAI"""
        return self.embeddings.embed_query(text)

    def generate_response(self, prompt: str) -> str:
        """Генерация ответа через OpenAI"""
        response = self.chat_model.invoke(prompt)
        return response.content

    def generate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        """Генерация ответа с раздельными system/user messages для OpenAI prompt caching.

        OpenAI автоматически кеширует prefix промпта (>1024 tokens).
        System message содержит статический контент (инструкции + taxonomy) — кешируется.
        User message содержит переменный контент (запрос, сессия) — не кешируется.
        Результат: до 50% экономии токенов и до 80% снижение латентности на cached portion.
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = self.analysis_model.invoke(messages)
        self._log_cache_stats(response)
        return response.content

    async def agenerate_embedding(self, text: str) -> List[float]:
        # Check the final text after normalization. Even 500 four-byte characters
        # fit the model context. Avoid a tokenizer download on a cold worker.
        client = self._short_embeddings if 0 < len(text) <= 500 else self.embeddings
        return await client.aembed_query(text)

    async def agenerate_response(self, prompt: str) -> str:
        """Async генерация ответа через LangChain ainvoke"""
        response = await self.chat_model.ainvoke(prompt)
        return response.content

    async def agenerate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        """Async версия generate_response_with_system для prompt caching."""
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = await self.analysis_model.ainvoke(messages)
        self._log_cache_stats(response)
        return response.content

    def _get_structured_model(self, output_schema: type):
        """Get or create cached structured output model."""
        if output_schema not in self._structured_cache:
            self._structured_cache[output_schema] = self.analysis_model.with_structured_output(output_schema)
        return self._structured_cache[output_schema]

    def _log_cache_stats(self, response) -> None:
        """Log prompt cache statistics from response metadata."""
        if hasattr(response, 'response_metadata'):
            token_usage = response.response_metadata.get('token_usage', {})
            prompt_details = token_usage.get('prompt_tokens_details', {})
            cached = prompt_details.get('cached_tokens', 0)
            total_prompt = token_usage.get('prompt_tokens', 0)
            if cached > 0:
                logger.info(f"Prompt cache hit: {cached}/{total_prompt} tokens cached ({cached/total_prompt*100:.0f}%)")
            elif total_prompt > 0:
                logger.debug(f"Prompt cache miss: 0/{total_prompt} tokens cached")

    def generate_structured_response(self, system_prompt: str, user_prompt: str, output_schema: type):
        """Structured output via OpenAI JSON schema — returns validated Pydantic model."""
        from langchain_core.messages import SystemMessage, HumanMessage

        structured_model = self._get_structured_model(output_schema)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        return structured_model.invoke(messages)

    async def agenerate_structured_response(self, system_prompt: str, user_prompt: str, output_schema: type):
        """Async structured output via OpenAI JSON schema — returns validated Pydantic model."""
        from langchain_core.messages import SystemMessage, HumanMessage

        structured_model = self._get_structured_model(output_schema)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        return await structured_model.ainvoke(messages)

    async def astream_response(self, prompt: str) -> AsyncIterator[str]:
        """Async streaming генерация через LangChain astream."""
        async for chunk in self.chat_model.astream(prompt):
            if chunk.content:
                yield chunk.content


class GroqLLM(AnalysisProvider, ResponseProvider):
    """Groq implementation — analysis + response only (no embeddings).

    Uses ChatGroq with with_structured_output for analysis.
    No prompt caching on Groq side — use GroqPromptStrategy for compact prompts.
    """

    def __init__(self, api_key: str):
        from langchain_groq import ChatGroq

        model = os.getenv('GROQ_ANALYSIS_MODEL', 'openai/gpt-oss-120b')
        temperature = float(os.getenv('ANALYSIS_TEMPERATURE', '0.2'))

        self.analysis_model_name = model
        self.strict_schema = model.startswith("openai/gpt-oss-") or model == "qwen/qwen3.8-27b"
        self.reasoning_effort = "none" if model == "qwen/qwen3.8-27b" else "low"
        self.analysis_identity = ("groq", model, temperature,
                                  os.getenv("ANALYSIS_MAX_TOKENS", "1024"), "strict-v2" if self.strict_schema else "")
        self._model = ChatGroq(
            model=model,
            groq_api_key=api_key,
            temperature=temperature,
            max_tokens=int(os.getenv("ANALYSIS_MAX_TOKENS", "1024")),
            timeout=float(os.getenv("ANALYSIS_TIMEOUT_SECONDS", "8")), max_retries=0,
        )
        self._structured_cache = {}

    def _get_structured_model(self, output_schema: type):
        if output_schema not in self._structured_cache:
            if self.strict_schema:
                from langchain_core.runnables import RunnableLambda
                schema = output_schema.model_json_schema()
                # Strict JSON Schema requires all keys, including nullable ones.
                for obj in [schema, *schema.get("$defs", {}).values()]:
                    if "properties" in obj:
                        obj["required"] = list(obj["properties"])
                        obj["additionalProperties"] = False
                        for field in obj["properties"].values():
                            field.pop("default", None)
                model = self._model.bind(
                    reasoning_effort=self.reasoning_effort,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": output_schema.__name__, "strict": True,
                                        "schema": schema},
                    },
                )
                structured = model | RunnableLambda(lambda msg: self._validate_output(output_schema, msg.content))
            else:
                structured = self._model.with_structured_output(output_schema)
            self._structured_cache[output_schema] = structured
        return self._structured_cache[output_schema]

    @staticmethod
    def _validate_output(output_schema, content):
        # Reject truncated objects before Pydantic defaults can quietly drop exclusions.
        parsed = output_schema.model_validate_json(content, strict=True, extra="forbid")
        for obj in (parsed, getattr(parsed, "follow_up_intent", None)):
            if obj is not None and obj.model_fields_set != type(obj).model_fields.keys():
                raise ValueError("Incomplete Groq structured output")
        return parsed

    # -- AnalysisProvider --

    def generate_structured_response(self, system_prompt: str, user_prompt: str, output_schema: type):
        from langchain_core.messages import SystemMessage, HumanMessage
        structured = self._get_structured_model(output_schema)
        return structured.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    async def agenerate_structured_response(self, system_prompt: str, user_prompt: str, output_schema: type):
        from langchain_core.messages import SystemMessage, HumanMessage
        structured = self._get_structured_model(output_schema)
        return await structured.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    def generate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        from langchain_core.messages import SystemMessage, HumanMessage
        response = self._model.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        return response.content

    async def agenerate_response_with_system(self, system_prompt: str, user_prompt: str) -> str:
        from langchain_core.messages import SystemMessage, HumanMessage
        response = await self._model.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        return response.content

    # -- ResponseProvider --

    def generate_response(self, prompt: str) -> str:
        response = self._model.invoke(prompt)
        return response.content

    async def agenerate_response(self, prompt: str) -> str:
        response = await self._model.ainvoke(prompt)
        return response.content

    async def astream_response(self, prompt: str) -> AsyncIterator[str]:
        async for chunk in self._model.astream(prompt):
            if chunk.content:
                yield chunk.content


class MockLLM(LLMInterface):
    """Mock implementation for testing without OpenAI API key."""

    def generate_embedding(self, text: str) -> List[float]:
        import hashlib
        import random

        hash_obj = hashlib.md5(text.encode())
        seed = int(hash_obj.hexdigest(), 16) % (2**32)

        random.seed(seed)
        return [random.uniform(-1, 1) for _ in range(int(os.getenv('VECTOR_DIMENSION', '1536')))]

    def generate_response(self, prompt: str) -> str:
        return (
            "Это мок-ответ от AI Budtender. "
            "Для полноценной работы настройте OPENAI_API_KEY в переменных окружения. "
            "Рекомендую попробовать товары из нашего ассортимента!"
        )


def get_llm() -> LLMInterface:
    """Фабрика для создания LLM провайдера"""
    mock_mode = os.getenv('MOCK_MODE', 'false').lower() == 'true'
    openai_api_key = os.getenv('OPENAI_API_KEY')
    
    if mock_mode or not openai_api_key:
        return MockLLM()
    else:
        return OpenAILLM(openai_api_key)
