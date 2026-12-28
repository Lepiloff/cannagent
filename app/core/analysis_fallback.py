"""One bounded retry on OpenAI for the live Groq analyzer."""
import asyncio
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.core.llm_interface import AnalysisProvider
from app.core.metrics import ANALYSIS_FAILOVER
from app.core.streamlined_analyzer import QueryAnalysis, failure_reason

logger = logging.getLogger(__name__)
Attempt = Callable[[], Awaitable[QueryAnalysis]]

_ORDINALS = (
    ("first", "second", "third", "fourth", "fifth"),
    ("primera", "segunda", "tercera", "cuarta", "quinta"),
    ("primero", "segundo", "tercero", "cuarto", "quinto"),
)
_POSITIONS = {word: i for words in _ORDINALS for i, word in enumerate(words)}
_ORDINAL = "|".join(_POSITIONS)
_PAIR = re.compile(rf"\b({_ORDINAL})\s+(?:and|y|vs\.?)\s+(?:(?:the|la|el)\s+)?({_ORDINAL})\b", re.I)


@dataclass
class AnalysisFallback:
    """Worker-local cooldown. Never retain prompts, sessions or answers."""

    provider: AnalysisProvider
    primary_seconds: float = 2.5
    total_seconds: float = 8.0
    _blocked_until: float = field(default=0, init=False)
    _failures: int = field(default=0, init=False)

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.primary_seconds, self.total_seconds)):
            raise ValueError("Analysis timeouts must be positive finite numbers")
        # Reserve at least half the budget even if the global timeout was shortened.
        self.primary_seconds = min(self.primary_seconds, self.total_seconds / 2)

    @staticmethod
    def verify_comparison(query, context, result: QueryAnalysis):
        """A valid JSON object may have lost the two positions and widened the comparison."""
        previous = (context or {}).get("recommended_strains")
        intent = result.follow_up_intent
        if not previous or not (result.is_follow_up or (intent and intent.action == "compare")):
            return
        pair = _PAIR.search(query)
        if not pair or len(re.findall(rf"\b(?:{_ORDINAL})\b", query, re.I)) != 2:
            return
        expected = {_POSITIONS[word.lower()] for word in pair.groups()}
        if result.specific_strain_names:
            # Named selections take precedence over indices in the follow-up executor.
            names = {name.casefold() for name in result.specific_strain_names}
            actual = {i for i, item in enumerate(previous)
                      if any(item.casefold() == name or item.casefold().startswith(name + " (") for name in names)}
        else:
            actual = set(intent.strain_indices or []) if intent else set()
        if expected != actual:
            raise ValueError("Missing comparison positions")

    def _record_failure(self, reason):
        self._failures += 1
        if reason in {"auth", "model_not_found", "model_decommissioned", "unsupported_value"}:
            delay = 300
        elif reason == "rate_limit" or self._failures >= 3:
            delay = 30
        else:
            return
        self._blocked_until = max(self._blocked_until, time.monotonic() + delay)
        self._failures = 0

    async def run(self, primary: Attempt, backup: Attempt) -> QueryAnalysis:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.total_seconds
        reason = "cooldown"
        if time.monotonic() >= self._blocked_until:
            try:
                async with asyncio.timeout(self.primary_seconds):
                    result = await primary()
                self._failures = 0
                return result
            except Exception as exc:
                # External cancellation must propagate without a second paid request.
                reason = failure_reason(exc)
                self._record_failure(reason)
                logger.warning("Groq analysis failed (%s), trying OpenAI", reason)

        try:
            if loop.time() >= deadline:
                # Cancellation cleanup on the first client can use the remaining budget.
                raise TimeoutError("No analysis time left for recovery")
            async with asyncio.timeout_at(deadline):
                result = await backup()
        except Exception:
            # A broken backup must not keep a recovered primary out of service.
            self._blocked_until = 0
            self._failures = 0
            ANALYSIS_FAILOVER.labels(reason, "failed").inc()
            raise
        result._recovered = True
        ANALYSIS_FAILOVER.labels(reason, "recovered").inc()
        return result
