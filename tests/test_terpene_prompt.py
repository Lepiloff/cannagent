"""Verify the response provider receives separate catalog traits and exclusions."""
import json
from unittest.mock import AsyncMock

import pytest

from app.core.streamlined_analyzer import StreamlinedQueryAnalyzer


@pytest.mark.asyncio
@pytest.mark.parametrize("language,question,flavor,excluded", [
    ("en", "Which lists Pinene without a pine flavor?", "lemon", "pine"),
    ("es", "¿Cuál tiene Pinene sin sabor a pino?", "limón", "pino"),
])
async def test_response_prompts_distinguish_terpenes_and_excluded_flavors(language, question, flavor, excluded):
    cards = [
        {"name": "A", "terpenes": ["Pinene"], "flavors": [flavor]},
        {"name": "B", "terpenes": ["Limonene"], "flavors": [excluded]},
    ]
    preferences = {"required_terpenes": ["Pinene"], "excluded_flavors": [excluded]}
    provider = AsyncMock()
    provider.agenerate_response.return_value = "A"
    streamed = []

    async def stream(prompt):
        streamed.append(prompt)
        yield "A"

    provider.astream_response = stream
    analyzer = StreamlinedQueryAnalyzer(provider)
    await analyzer.agenerate_response_only(question, cards, language, preferences=preferences)
    chunks = analyzer.astream_response_only(question, cards, language, preferences=preferences)
    assert [chunk async for chunk in chunks] == ["A"]

    prompt = provider.agenerate_response.await_args.args[0]
    assert streamed == [prompt]
    rules, data = prompt.rsplit("\n", 1)
    assert "Copy terpene names verbatim" in rules
    assert "flavors only from that card's flavors" in rules
    assert "Apply flavor exclusions only to flavors" in rules
    assert json.loads(data) == {"question": question, "cards": cards, "previous_preferences": preferences}
