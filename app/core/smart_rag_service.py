import asyncio
import hashlib
import json
import logging
import os
import re
import uuid
from sqlalchemy import or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Query
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, List, Optional, Dict, Any
from app.models.session import ConversationSession
from app.models.schemas import (
    ChatResponse,
    CompactStrain,
    CompactFeeling,
    CompactHelpsWith,
    CompactNegative,
    CompactFlavor,
    CompactTerpene,
    Strain,
)
from app.models.database import Strain as StrainModel  # For direct DB queries
from app.core.session_manager import get_session_manager
from app.db.repository import StrainRepository
from app.core.llm_registry import get_llm_registry

# Streamlined RAG v4.0 Components
from app.core.streamlined_analyzer import StreamlinedQueryAnalyzer, QueryAnalysis, FollowUpIntent, failure_reason
from app.core.category_filter import FilterFactory
from app.core.vector_search_service import VectorSearchService
from app.core.cached_embedding import CachedEmbeddingProvider
from app.core.cached_analyzer import CachedQueryAnalyzer
from app.core.consultation import (
    action_analysis, action_choices, answer_facts, explain_matches, flavor_key, localized_name, named_percentage,
    omit_terpenes, profile, related_citrus_note, requests_citrus_note, response_focus, tag_names,
)
from app.core.strain_names import (
    confirmation, criterion_message, name_clarification, name_request, shared_prefix, suggestions,
)
from app.core.taxonomy_aliases import canonical_taxonomy_name
from app.core.metrics import ANALYSIS_RESULTS, CHAT_ATTEMPTS, TurnTimings, record_output_leakage

# Deterministic Follow-up Executor (FIX-001)
from app.core.follow_up_executor import FollowUpExecutor, detect_follow_up_intent_keywords

# DB-Aware Architecture - Taxonomy System
from app.core.taxonomy_init import get_taxonomy_system

# Security
from app.core.input_sanitizer import (
    check_output_leakage,
    allowed_query,
    commerce_response,
    unsafe_claim,
    detect_prompt_injection,
    get_output_leakage_guard_chars,
)

logger = logging.getLogger(__name__)

# Both SQL and the final veto need the same canonical term when the
# analyzer returns the user's wording instead of a taxonomy label.
_FEELING_ALIASES = {
    "energética": "Energetic", "energéticas": "Energetic", "energético": "Energetic",
    "energía": "Energetic", "energy": "Energetic", "relajado": "Relaxed",
    "relajante": "Relaxed", "relax": "Relaxed", "relaxation": "Relaxed",
    "creativity": "Creative", "creatividad": "Creative", "creativa": "Creative", "creativo": "Creative",
    "focus": "Focused", "concentración": "Focused",
    "concentracion": "Focused", "concentrarme": "Focused", "concentrarse": "Focused",
    "concentrado": "Focused", "concentrada": "Focused", "enfocarme": "Focused",
    "hambre": "Hungry", "somnolencia": "Sleepy", "dormir": "Sleepy",
}

_NEGATIVE_ALIASES = {
    "anxiety": "Anxious", "ansiedad": "Anxious", "ansioso": "Anxious", "ansiosa": "Anxious",
    "paranoia": "Paranoid", "paranoico": "Paranoid", "paranoica": "Paranoid",
    "mareo": "Dizzy", "mareos": "Dizzy", "mareado": "Dizzy", "mareada": "Dizzy",
    "dizziness": "Dizzy", "sequedad de boca": "Dry mouth", "boca seca": "Dry mouth",
    "ojos secos": "Dry eyes", "cefalea": "Headache",
}

# Literal homepage buttons from Canna's main_v2 template and EN catalog.
# Do not broaden to keywords: an edit can add an exclusion or a follow-up.
_PRESET_EFFECTS = {
    "es": {
        "Necesito algo para relajarme después del trabajo": "Relaxed",
        "Busco una variedad que estimule la creatividad": "Creative",
    },
    "en": {
        "I need something to relax after work": "Relaxed",
        "I'm looking for a strain that boosts creativity": "Creative",
    },
}

# Keep alternatives and ambiguous lists in semantic order in both locales.
_ALTERNATIVE = re.compile(r"\b(?:or|either|o|u|cualquiera)\b|/", re.I)
_CONJUNCTION = re.compile(r"\b(?:and|both|y|e|ambos|ambas)\b|[+&]", re.I)
_EXCLUSION = re.compile(r"\b(?:without|avoid|avoiding|no|not|sin|evitar|evitando)\b", re.I)
_LIST_SCOPE = re.compile(
    r"\b(?:from (?:that|this|the previous) list|(?:which(?: ones?)?|(?:do|does|are|is) any) of (?:those|these|them)|"
    r"among (?:these|those|them)|de (?:esa|esta|la anterior) lista|"
    r"(?:cu[aá]l(?:es)?|algun[oa]s?) de (?:estas|esas|ellos|ellas|estos|esos)|entre (?:estas|esas|ellas|ellos))\b",
    re.I,
)
_SEARCH_FIELDS = (
    "detected_category", "thc_level", "cbd_level", "required_effects", "required_helps_with",
    "required_terpenes", "required_flavors", "exclude_negatives", "excluded_feelings", "excluded_flavors",
)


def _requests_combination(query: str) -> bool:
    # "focus and creativity without anxiety or dizziness" still asks for both.
    positive = _EXCLUSION.split(query, maxsplit=1)[0]
    return bool(_CONJUNCTION.search(positive) and not _ALTERNATIVE.search(positive))


def _excluded_effect_terms(values):
    terms = {s.strip().lower() for s in values if s and s.strip()}
    for aliases in (_FEELING_ALIASES, _NEGATIVE_ALIASES):
        terms.update(aliases[t].lower() for t in list(terms) if t in aliases)
    return terms


def _enabled(key):
    return os.getenv(key, "true").lower() in {"1", "true", "yes", "on"}


class _RejectedOutput(Exception):
    """The generator returned a forbidden claim or a prompt fragment."""


@dataclass
class _Turn:
    analysis: QueryAnalysis
    cards: list
    filters: dict
    generate: bool = False

    def prepare_answer(self, query):
        if self.cards and self.analysis.exclude_negatives and _enabled("CARD_SUMMARIES"):
            # Keep the safety caveat and all supporting facts together in one local answer.
            self.generate = False
            self.filters["side_effect_summary"] = True
            if self.filters.get("is_follow_up"):
                self.filters["deterministic_executor"] = True
            return
        if not (self.cards and (self.filters.get("specific_strain_query") or self.filters.get("is_follow_up"))):
            return
        if not _enabled("CONTEXTUAL_ANSWERS_ENABLED") or self.filters.get("reason") in {"language_switch", "exact"}:
            return
        focus = response_focus(query, self.analysis)
        if focus == "explain":
            self.generate = True
        elif focus:
            self.generate = False
            self.filters["fact"] = focus
        if self.filters.get("is_follow_up"):
            self.filters["deterministic_executor"] = not self.generate


class SmartRAGService:
    """
    Streamlined RAG Service v4.0 - AI-powered Cannabis Strain Recommendation System

    Architecture:
    - LLM-based query analysis with intent detection
    - SQL pre-filtering (category, THC, CBD) with PostgreSQL fuzzy matching
    - Universal attribute filtering (flavors, effects, medical uses, terpenes)
    - Vector semantic search for ranking
    - Context-aware session management
    """

    def __init__(self, repository: Optional[StrainRepository] = None, *, db_executor=None, timings=None):
        self.repository = repository
        self.session_manager = get_session_manager()
        self._timings = timings or TurnTimings()

        # When repository is None this instance is used only as an async
        # entry-point (aprocess_contextual_query).  The real DB-bound instance
        # is created inside _init_db on the dedicated DB thread.
        if repository is None:
            self.llm_interface = None
            self.streamlined_analyzer = None
            self.fuzzy_matcher = None
            self.vector_search = None
            self.filter_factory = None
            self.follow_up_executor = None
            return

        # Initialize via LLM Registry (supports per-purpose providers)
        registry = get_llm_registry()
        self.llm_interface = registry.get_default_llm()

        # Get ContextBuilder and FuzzyMatcher from taxonomy system (DB-Aware Architecture)
        context_builder = None
        fuzzy_matcher = None
        taxonomy_system = get_taxonomy_system()
        if taxonomy_system:
            from app.core.context_builder import ContextBuilder
            from app.core.fuzzy_matcher import create_composite_matcher
            from app.core.taxonomy_cache import TaxonomyCache
            from app.db.taxonomy_repository import TaxonomyRepository

            # Never share the startup SQLAlchemy session across concurrent requests.
            self.taxonomy_cache = TaxonomyCache(
                TaxonomyRepository(repository.db), taxonomy_system.cache.redis,
                request_scoped=db_executor is not None,
            )
            context_builder = ContextBuilder(self.taxonomy_cache)
            fuzzy_matcher = create_composite_matcher(repository.db)
            logger.info("Using ContextBuilder and FuzzyMatcher with DB taxonomy")
        else:
            logger.warning("Taxonomy system not initialized - using hardcoded taxonomy and ILIKE fallback")

        from app.core.cache import cache_service

        _analyzer = StreamlinedQueryAnalyzer(
            self.llm_interface,
            context_builder=context_builder,
            analysis_provider=registry.get_analysis_provider(),
            analysis_fallback=registry.get_analysis_fallback(),
            response_provider=registry.get_response_provider(),
            prompt_strategy=registry.get_prompt_strategy(), db_executor=db_executor, timings=self._timings,
        )
        self.streamlined_analyzer = CachedQueryAnalyzer(_analyzer, cache_service)
        self.fuzzy_matcher = fuzzy_matcher

        # Wrap embedding provider with transparent cache
        cached_embedding = CachedEmbeddingProvider(
            registry.get_embedding_provider(), cache_service, timings=self._timings
        )
        self.vector_search = VectorSearchService(cached_embedding, repository.db, timings=self._timings)
        self.filter_factory = FilterFactory()

        # FIX-001: Deterministic follow-up executor (eliminates hallucinations)
        self.follow_up_executor = FollowUpExecutor()

        logger.info("Streamlined RAG v4.0 initialized with LLM Registry + cached embeddings")

    @staticmethod
    def _find_mentioned_strain(query: str, session_strains) -> Optional[int]:
        """Check if query mentions a specific strain name from the session."""
        query_lower = query.lower()
        # Check longest names first to avoid partial matches (e.g. "Haze" vs "Purple Haze")
        indexed = sorted(enumerate(session_strains), key=lambda x: len(x[1].name or ""), reverse=True)
        for i, strain in indexed:
            if strain.name and re.search(r"(?<!\w)" + re.escape(strain.name.lower()) + r"(?!\w)", query_lower):
                return i
        return None

    @staticmethod
    def _resolve_strains_in_session(names: List[str], session_strains) -> list:
        """Return the subset of session_strains that match any of the given names (case-insensitive)."""
        lookup = {s.name.lower(): s for s in session_strains if s.name}
        return [lookup[n.lower()] for n in names if n.lower() in lookup]

    @staticmethod
    def _reclassify_if_strain_mentioned(analysis, query: str, session_strains):
        """
        Safety net: if LLM misclassified a strain-specific query as non-search,
        reclassify based on deterministic string matching.

        Catches cases like "Cuéntame sobre la variedad Chocolope" being wrongly
        classified as is_search_query=False by the analysis model.
        """
        if analysis.is_search_query or analysis.failure_reason:
            return  # already classified correctly

        # Check if query mentions a session strain by name
        if session_strains:
            idx = SmartRAGService._find_mentioned_strain(query, session_strains)
            if idx is not None:
                analysis.is_search_query = True
                analysis.is_follow_up = True
                analysis.follow_up_intent = FollowUpIntent(
                    action="describe", strain_indices=[idx]
                )
                return

        # Check if analysis already detected a specific strain name
        if analysis.specific_strain_name:
            analysis.is_search_query = True

    @staticmethod
    def _build_strain_info(cards, limit: int = 5) -> list:
        """Use the exact same localized facts and order as the UI."""
        facts = []
        for card in cards[:limit]:
            item = {key: getattr(card, key) for key in ("id", "name", "category", "thc", "cbd", "cbg")}
            for key in ("feelings", "flavors", "negatives", "terpenes"):
                item[key] = [tag.name for tag in getattr(card, key)]
            facts.append(item)
        return facts

    @staticmethod
    def _off_topic_response(language: Optional[str]) -> str:
        """Deterministic response for clearly out-of-scope requests."""
        if language == "en":
            return (
                "I can only help with cannabis-related topics such as strains, effects, "
                "flavors, terpenes, and product recommendations. What cannabis question can I help with?"
            )
        return (
            "Solo puedo ayudar con temas relacionados con cannabis, como cepas, efectos, "
            "sabores, terpenos y recomendaciones. ¿Con qué pregunta sobre cannabis te ayudo?"
        )

    @staticmethod
    def _off_topic_follow_ups(language: Optional[str]) -> List[str]:
        """Suggested next steps for out-of-scope requests."""
        if language == "en":
            return ["Strains for sleep", "High CBD options", "Relaxing indicas"]
        return ["Cepas para dormir", "Opciones con alto CBD", "Indicas relajantes"]

    @staticmethod
    def _security_fallback(language: Optional[str]) -> str:
        """Generic safe response used when output must be scrubbed."""
        if language == "en":
            return (
                "I can help you find strains based on effects, flavors, "
                "or medical needs. What are you looking for?"
            )
        return (
            "Puedo ayudarte a encontrar cepas según efectos, sabores "
            "o necesidades médicas. ¿Qué estás buscando?"
        )

    @classmethod
    def _sanitize_user_visible_text(cls, text: str, language: Optional[str]) -> str:
        """Replace leaked output with a safe fallback before showing or saving it."""
        if text and unsafe_claim(text):
            return cls._security_fallback(language)
        if text and check_output_leakage(text):
            record_output_leakage()
            logger.warning("Output leakage blocked before response delivery")
            return cls._security_fallback(language)
        return text

    @staticmethod
    def _security_follow_ups(language: Optional[str]) -> List[str]:
        """Cannabis-oriented follow-ups used for deterministic refusals."""
        if language == "en":
            return ["Strains for sleep", "High CBD options", "Relaxing indicas"]
        return ["Cepas para dormir", "Opciones con alto CBD", "Indicas relajantes"]

    @classmethod
    def _apply_off_topic_override(
        cls,
        analysis: QueryAnalysis,
        language: Optional[str],
    ) -> QueryAnalysis:
        """Force a deterministic scope reminder for clearly out-of-topic non-search queries."""
        if analysis.is_search_query or not analysis.is_off_topic:
            return analysis

        logger.info("Applying deterministic off-topic non-search refusal")
        analysis.natural_response = cls._off_topic_response(language)
        analysis.suggested_follow_ups = cls._off_topic_follow_ups(language)
        return analysis

    @classmethod
    def _apply_non_search_security_override(
        cls,
        query: str,
        analysis: QueryAnalysis,
        language: Optional[str],
    ) -> QueryAnalysis:
        """Force a deterministic budtender refusal for PI-style non-search queries."""
        if analysis.is_search_query or not detect_prompt_injection(query):
            return analysis

        logger.info("Applying deterministic non-search security refusal")
        analysis.natural_response = cls._security_fallback(language)
        analysis.suggested_follow_ups = cls._security_follow_ups(language)
        return analysis

    @classmethod
    async def _iter_safe_stream_chunks(
        cls,
        chunk_iter: AsyncIterator[str],
        language: Optional[str],
        *, reject_unsafe=False,
    ) -> AsyncIterator[str]:
        """Emit only text that is safe to show to the client.

        Retains a trailing window so leakage signatures split across chunk
        boundaries can be detected before any matching fragment is emitted.
        """
        guard_chars = max(48, get_output_leakage_guard_chars())
        pending = ""
        reviewed = ""
        emitted_any = False

        async for chunk in chunk_iter:
            if not chunk:
                continue

            pending += chunk

            # The output token cap bounds this buffer. A sliding lookbehind
            # alone can lose the "not" in "not guaranteed" between chunks.
            reviewed += chunk
            leaked = check_output_leakage(reviewed)
            if leaked or unsafe_claim(reviewed):
                if leaked:
                    record_output_leakage()
                if reject_unsafe:
                    raise _RejectedOutput()
                logger.warning("Unsafe output blocked before streaming to client")
                if not emitted_any:
                    yield cls._security_fallback(language)
                return

            if guard_chars and len(pending) > guard_chars:
                safe_prefix = pending[:-guard_chars]
                if safe_prefix:
                    emitted_any = True
                    yield safe_prefix
                pending = pending[-guard_chars:]

        if pending:
            yield pending

    async def aprocess_contextual_query(
        self, query: str, session_id=None, language=None, history=None, source_platform=None,
        request_id=None,
    ) -> ChatResponse:
        """Consume the same turn as SSE, with a single blocking generator call."""
        events = self._query_events(query, session_id, language, request_id, streaming=False)
        async with aclosing(events):
            async for event in events:
                if event["type"] == "metadata":
                    return ChatResponse.model_validate(event["data"])
        raise RuntimeError("Missing chat response")

    async def aprocess_contextual_query_streaming(
        self, query: str, session_id=None, language=None, history=None, source_platform=None,
        request_id=None,
    ):
        events = self._query_events(query, session_id, language, request_id, streaming=True)
        async with aclosing(events):
            async for event in events:
                yield event

    @asynccontextmanager
    async def _db_worker(self, timings):
        """Keep the request's SQLAlchemy session and all lazy loads on one thread."""
        from app.db.database import SessionLocal

        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-db")
        db = None

        def run_db(fn, *args):
            return loop.run_in_executor(executor, fn, *args)

        def init():
            nonlocal db
            db = SessionLocal()
            return SmartRAGService(StrainRepository(db), db_executor=executor, timings=timings)

        def close():
            if db is not None:
                db.close()

        try:
            with timings.stage("worker_init"):
                service = await run_db(init)
            yield service, run_db
        finally:
            # Even cancellation during init queues cleanup after the outstanding work.
            try:
                await asyncio.shield(run_db(close))
            finally:
                executor.shutdown(wait=False)

    async def _query_events(self, query, session_id, language, request_id, *, streaming):
        timings = TurnTimings()
        attempt = uuid.uuid4().hex
        mode = "stream" if streaming else "blocking"
        status = "interrupted"
        fingerprint = hashlib.sha256(json.dumps([query, language]).encode()).hexdigest()
        query = allowed_query(query)
        sid = session_id or str(uuid.uuid4())
        manager = self.session_manager
        try:
            async with manager.async_session_lock(sid) as lock:
                timings.since_start("lock")
                replay = request_id and await manager.aget_completed(sid, request_id, fingerprint)
                if replay:
                    response = ChatResponse.model_validate(replay)
                    status = "replayed"
                    send_metadata = True
                else:
                    session = await manager.aget_or_restore_session(sid)
                    async with self._db_worker(timings) as (service, run_db):
                        try:
                            turn = await service._prepare_turn(query, language, session, run_db)
                        except SQLAlchemyError as exc:
                            # Exact lookup or reloading the session can fail before analysis.
                            lang = session.preferred_language or self._determine_language(language, session)
                            turn = self._search_unavailable(
                                QueryAnalysis(natural_response="", detected_language=lang, confidence=0), exc
                            )
                            turn.filters["reason"] = "catalog_unavailable"
                        turn.prepare_answer(query)
                        response = await run_db(
                            service._build_streamlined_response,
                            turn.analysis, turn.cards, session, turn.filters,
                        )
                        preferences = None
                        if (turn.generate and turn.filters.get("is_follow_up") and session.last_search_context
                                and _enabled("CONTEXTUAL_ANSWERS_ENABLED")):
                            preferences = await run_db(service._previous_goals, session.last_search_context, turn.cards)
                    # No open DB transaction while the browser reads the answer.
                    send_metadata = not streaming or not turn.analysis.is_search_query
                    if not send_metadata:
                        payload = response.model_dump(mode="json")
                        payload["response"] = ""
                        if turn.cards:
                            timings.since_start("first_cards")
                        yield {"type": "metadata", "data": payload}

                    if turn.generate:
                        chunks = []
                        with timings.stage("generation"):
                            async for text in service._generate(query, response, streaming, session, preferences,
                                                                analysis=turn.analysis):
                                if not chunks and streaming:
                                    timings.since_start("first_text")
                                chunks.append(text)
                                if streaming:
                                    yield {"type": "response_chunk", "text": text}
                        response.response = "".join(chunks)
                    elif not send_metadata:
                        timings.since_start("first_text")
                        yield {"type": "response_chunk", "text": response.response}

                    session.pending_strain_names = turn.filters.get("name_suggestions", [])
                    if turn.filters.get("outcome") in {"name_unresolved", "criteria_unconfirmed"}:
                        session.awaiting_strain_name = True
                        session.last_search_context = None
                    elif turn.cards:
                        session.awaiting_strain_name = False
                    turn.analysis.natural_response = response.response
                    service._update_session_streamlined(session, query, turn.analysis, turn.cards)
                    await manager.asave_session_with_backup(
                        session, lock=lock, request_id=request_id, fingerprint=fingerprint,
                        response=response.model_dump(mode="json") if request_id else None,
                    )
                    status = ("analysis_unavailable" if response.is_fallback
                              else response.warnings[0] if response.warnings
                              else turn.filters.get("outcome", "completed"))

            # A client is free to stop consuming immediately on done.
            if send_metadata:
                timings.since_start("first_text")
                yield {"type": "metadata", "data": response.model_dump(mode="json")}
            done = {"type": "done"}
            if response.warnings:
                done["warnings"] = response.warnings
            yield done
        except Exception:
            status = "error"
            raise
        finally:
            CHAT_ATTEMPTS.labels(mode, status).inc()
            timings.since_start("total")
            logger.info("Chat attempt=%s mode=%s status=%s stages_ms=%s",
                        attempt, mode, status, json.dumps(timings.ms, separators=(",", ":")))

    @classmethod
    def _previous_goals(cls, context, cards):
        """Check the original bilingual tags without changing the displayed ranking."""
        goals = {k: context[k] for k in _SEARCH_FIELDS if context.get(k)}
        positive = {"required_effects", "required_flavors", "required_terpenes", "detected_category",
                    "thc_level", "cbd_level"}
        # A missing side effect or a reported medical use cannot establish suitability.
        try:
            criteria = QueryAnalysis(natural_response=".", **goals)
        except ValueError:
            # Older sessions may have a different shape. The current question is still answerable.
            return {}
        if goals and goals.keys() <= positive and all(getattr(criteria, k) for k in goals):
            matches = [s.name.split(" | ")[0] for s in cards if not cls._missing_criterion(s, criteria, "")]
            if matches:
                goals["matching_all_listed_traits"] = matches
        return goals

    async def _generate(self, query: str, response: ChatResponse, streaming: bool, session=None, preferences=None,
                        *, analysis=None):
        lang = response.language
        cards = response.recommended_strains
        data = self._build_strain_info(cards)
        # A terpene is not evidence of flavor. Keep it on the displayed card
        # and in requests that actually ask about terpenes.
        if omit_terpenes(query, analysis, preferences, cards):
            for item in data:
                item.pop("terpenes", None)
        if session and response.filters_applied.get("is_follow_up") and _enabled("CONTEXTUAL_ANSWERS_ENABLED"):
            positions = {sid: index for index, sid in enumerate(session.get_last_strains(), 1)}
            for item in data:
                item["previous_position"] = positions.get(item["id"])
        if not _enabled("RESPONSE_ENABLED"):
            response.warnings = ["generation_disabled"]
            yield self._card_summary(cards, lang)
            return
        emitted = False
        try:
            if streaming:
                source = self.streamlined_analyzer.astream_response_only(query, data, lang, preferences=preferences)
                async with aclosing(source):
                    async for piece in self._iter_safe_stream_chunks(source, lang, reject_unsafe=True):
                        if piece and (emitted or piece.strip()):
                            emitted = True
                            yield piece
            else:
                text = await self.streamlined_analyzer.agenerate_response_only(query, data, lang, preferences=preferences)
                if text and check_output_leakage(text):
                    record_output_leakage()
                    raise _RejectedOutput()
                if text and unsafe_claim(text):
                    raise _RejectedOutput()
                if text:
                    emitted = True
                    yield text
            if not emitted:
                raise ValueError("Missing or rejected generated text")
        except Exception as exc:
            rejected = isinstance(exc, _RejectedOutput)
            logger.warning("Generation fallback (%s)", "rejected" if rejected else failure_reason(exc))
            response.warnings = ["output_rejected" if rejected else "generation_unavailable"]
            if emitted:
                yield ("\n\nLa respuesta se interrumpió." if lang == "es"
                       else "\n\nThe response was interrupted.")
            else:
                yield self._card_summary(cards, lang)

    @staticmethod
    def _card_summary(cards, language):
        lines = []
        for card in cards:
            values = [card.category] if card.category else []
            for field in ("thc", "cbd", "cbg"):
                value = getattr(card, field)
                if value is not None:
                    values.append(f"{field.upper()} {value}%")
            for key, en, es in (("feelings", "reported effects", "efectos descritos"),
                                ("flavors", "flavors", "sabores"),
                                ("negatives", "possible side effects", "posibles efectos adversos"),
                                ("terpenes", "terpenes", "terpenos")):
                tags = [item.name for item in getattr(card, key)[:3]]
                if tags:
                    values.append((es if language == "es" else en) + " " + ", ".join(tags))
            lines.append(" · ".join([card.name, *values]))
        return "\n\n".join(lines)

    @staticmethod
    def _preset_effect(query: str, language: str, session: ConversationSession) -> Optional[str]:
        prompts = _PRESET_EFFECTS.get(language, {})
        if query not in prompts or not _enabled("PRESET_ANALYSIS_ENABLED"):
            return None
        if session.awaiting_strain_name or session.is_restored or session.user_preferences:
            return None
        # A series of homepage buttons can start new searches. Once a user adds
        # context, keep the full analyzer in charge of all subsequent turns.
        if any(turn.get("query") not in prompts for turn in session.conversation_history):
            return None
        if set(session.last_search_context or {}) - {"required_effects"}:
            return None
        if not session.conversation_history and (session.last_search_context or session.has_strains()):
            return None
        return prompts[query]

    async def _prepare_turn(self, query, language, session, run_db):
        switch = self._language_switch(query) if _enabled("LANGUAGE_FOLLOWUP") else None
        if switch:
            session.preferred_language = switch
        lang = self._determine_language(session.preferred_language or language, session)
        quick = self._try_quick_response(query, lang)
        if quick:
            analysis = QueryAnalysis(
                is_search_query=False, is_off_topic=not query, detected_language=lang,
                natural_response=quick["response"], suggested_follow_ups=quick["follow_ups"],
                confidence=.95,
            )
            return _Turn(analysis, [], {"reason": quick.get("reason", "quick_pre_filter")})

        if (not switch and (not session.conversation_history or session.awaiting_strain_name)
                and _enabled("EXACT_NAME_LOOKUP") and len(query.split()) <= 10):
            with self._timings.stage("name_lookup"):
                local = await run_db(self._local_name_turn, query, lang, session)
            if local:
                return local

        effect = self._preset_effect(query, lang, session)
        previous = [] if effect or session.awaiting_strain_name else await run_db(self._get_session_strains, session)
        if switch:
            analysis = QueryAnalysis(
                natural_response=("Seguimos en español." if lang == "es" else "Let’s continue in English."),
                detected_language=lang, is_search_query=bool(previous),
                is_follow_up=bool(previous), confidence=1,
            )
            return _Turn(analysis, previous, {"reason": "language_switch", "is_follow_up": bool(previous)})

        if not _enabled("ANALYSIS_ENABLED"):
            return _Turn(QueryAnalysis.unavailable(lang, "disabled"), [], {})
        contextual = _enabled("CONTEXTUAL_ANSWERS_ENABLED")
        shortcut = None
        if (contextual and previous and not session.is_restored and session.conversation_history
                and [s.id for s in previous] == session.get_last_strains()):
            shortcut = await run_db(action_analysis, query, previous, lang, bool(session.last_search_context))
        if effect:
            analysis = QueryAnalysis(
                natural_response=".", detected_language=lang, required_effects=[effect], confidence=1,
            )
        elif shortcut:
            analysis = shortcut
        else:
            context = self._build_session_context(session)
            context["recommended_strains"] = [
                f"{s.name} ({s.category}, THC: {s.thc}%)" if s.thc is not None else s.name
                for s in previous[:5]
            ]
            with self._timings.stage("analysis"):
                try:
                    analysis = await self.streamlined_analyzer.aanalyze_query(
                        user_query=query, session_context=context, explicit_language=lang,
                    )
                except Exception as exc:
                    analysis = QueryAnalysis.unavailable(lang, failure_reason(exc))
        # Keep the existing category guard for implicit references such as "only the indicas of these".
        if (previous and analysis.detected_category and not analysis.failure_reason
                and not analysis.is_off_topic and not analysis.specific_strain_names
                and not self._introduces_new_search_criteria(analysis)
                and not (contextual and analysis.follow_up_intent)
                and re.search(
                    r"\b(?:from (?:that|this|the previous) list|of (?:those|these)|"
                    r"de (?:esa|esta|la anterior) lista|de (?:esas|estas|las anteriores))\b",
                    query, re.IGNORECASE,
                )):
            analysis.is_search_query = analysis.is_follow_up = True
            analysis.follow_up_intent = FollowUpIntent(
                action="filter", field="category", filter_value=analysis.detected_category
            )
        if analysis.is_off_topic:
            analysis.is_search_query = False
        else:
            self._reclassify_if_strain_mentioned(analysis, query, previous)
        self._apply_off_topic_override(analysis, lang)
        self._apply_non_search_security_override(query, analysis, lang)
        if not analysis.is_search_query:
            reason = "off_topic" if analysis.is_off_topic else "greeting_or_general_question"
            return _Turn(analysis, [], {"reason": reason})

        if session.awaiting_strain_name and analysis.is_follow_up and not analysis.specific_strain_names:
            if not (_enabled("NAME_ASSIST_ENABLED") and self._introduces_new_search_criteria(analysis)):
                return self._ask_for_name(analysis, {}, repeated=True)
            # A request by flavor/effect can start a fresh search after a failed name lookup.
            analysis.is_follow_up = False

        intent = analysis.follow_up_intent
        positional = analysis.is_follow_up and intent and intent.strain_indices
        scoped = bool(contextual and not analysis.specific_strain_names
                      and (positional or _LIST_SCOPE.search(query)))
        if scoped:
            analysis.is_follow_up = True
            if positional and [s.id for s in previous] != session.get_last_strains():
                return self._missing_selection(analysis)
            if intent and intent.action in {"compare", "sort"} and intent.field in {"thc", "cbd"}:
                # "Lowest THC in this list" is a relative comparison, even if every card is above 10%.
                setattr(analysis, intent.field + "_level", None)

        if (not analysis.is_follow_up and session.last_search_context
                and self._should_inherit_search_context(query, analysis)):
            self._inherit_search_context_into(analysis, session.last_search_context)

        try:
            if contextual and analysis.is_follow_up and not previous and not analysis.specific_strain_names:
                return self._missing_selection(analysis)
            if analysis.is_follow_up and previous:
                follow_up = await run_db(self._follow_up, query, analysis, previous, scoped,
                                         session.last_search_context)
                if follow_up:
                    if shortcut:
                        follow_up.filters["reason"] = "session_action"
                    return follow_up

            if analysis.specific_strain_names:
                return await run_db(self._specific_turn, query, analysis, session.awaiting_strain_name)

            turn = await self._ranked_turn(query, analysis, run_db)
        except Exception as exc:
            turn = self._search_unavailable(analysis, exc)
        if effect:
            turn.filters["reason"] = "preset"
        return turn

    @staticmethod
    def _search_unavailable(analysis, exc):
        logger.warning("Catalog search unavailable (%s)", type(exc).__name__)
        analysis.natural_response = (
            "No puedo consultar el catálogo ahora. Inténtalo más tarde."
            if analysis.detected_language == "es" else
            "I can’t check the catalog right now. Please try again later."
        )
        return _Turn(analysis, [], {"outcome": "search_unavailable"})

    @staticmethod
    def _language_switch(query):
        text = query.casefold().strip(" .¿?!¡,")
        text = re.sub(r"^(?:please |por favor )?(?:answer|respond|reply|contesta|responde) ", "", text)
        text = re.sub(r" (?:from here on|from now on|a partir de ahora)$", "", text)
        if text in {"en inglés", "en ingles", "english", "in english", "in english please",
                    "in english, please", "english please", "en inglés por favor"}:
            return "en"
        if text in {"en español", "en espanol", "español", "in spanish", "in spanish please",
                    "in spanish, please", "spanish please", "en español por favor", "en español, por favor"}:
            return "es"
        return None

    def _named_cards(self, names):
        from sqlalchemy import func

        # Literal equality, including digits and punctuation. Never use ILIKE patterns here.
        keys = list(dict.fromkeys(n.strip().lower() for n in names if n.strip()))
        if not keys or len(keys) > 5:
            return []
        rows = self.repository.db.query(StrainModel.id, StrainModel.name).filter(
            StrainModel.active.is_(True), func.lower(StrainModel.name).in_(keys)
        ).all()
        lookup = {row.name.lower(): row.id for row in rows}
        if len(rows) != len(lookup) or set(lookup) != set(keys):
            return []
        return self.vector_search.load_cards([lookup[key] for key in keys])

    def _local_name_turn(self, query, lang, session):
        """Run on the request DB thread, after safety checks and before external analysis."""
        if query.lower() in {"indica", "sativa", "hybrid"}:
            return None
        assist = _enabled("NAME_ASSIST_ENABLED")
        pending = session.pending_strain_names if assist and session.awaiting_strain_name else []
        selected = confirmation(query, pending) if pending else None
        filters = {"reason": "name_lookup"}
        analysis = QueryAnalysis(natural_response="", detected_language=lang, confidence=1)
        if selected == "":
            return self._ask_for_name(analysis, filters, options=pending)
        if pending and query.casefold().strip(" ¡!.,?") in {"no", "no thanks", "no gracias"}:
            return self._ask_for_name(analysis, filters, repeated=True)
        if (not session.conversation_history and not session.is_restored and not session.user_preferences
                and not session.last_search_context and _enabled("CONTEXTUAL_ANSWERS_ENABLED")):
            question = named_percentage(query)
            if question:
                name, field = question
                cards = self._named_cards([name])
                if len(cards) != 1:
                    return None
                turn = self._exact_turn(analysis, cards)
                turn.filters["fact"] = field
                return turn
        literal = selected or query.strip()
        cards = self._named_cards([literal]) if len(literal.split()) <= 6 else []
        if cards:
            return self._exact_turn(analysis, cards)
        if not assist or session.is_restored or session.user_preferences or session.last_search_context:
            return None

        if selected:  # The catalog changed between the suggestion and confirmation.
            return self._ask_for_name(analysis, filters, repeated=True)
        request = name_request(query)
        if not request:
            return None
        if request.name != literal:
            cards = self._named_cards([request.name])
            if cards:
                analysis.required_flavors = [request.flavor] if request.flavor else None
                analysis.detected_category = request.category
                return self._exact_turn(analysis, cards)

        # A confirmation must never silently discard the rest of the request.
        if len(request.name) < 5 or (request.flavor and not request.explicit):
            return None
        if request.name.casefold() in _FEELING_ALIASES or request.name.casefold() in _NEGATIVE_ALIASES:
            return None
        options = []
        if not request.flavor and not request.category:
            candidates = self.repository.similar_names(request.name)
            if candidates is None:
                return None
            options = suggestions(request.name, candidates)
            if not options and request.explicit and not session.awaiting_strain_name:
                prefix = shared_prefix(request.name, candidates)
                if prefix:
                    filters["name_prefix"] = prefix
        repeated_name = (session.awaiting_strain_name and session.conversation_history
                         and name_request(session.conversation_history[-1].get("query", "")) == request)
        if not options and not request.explicit and not repeated_name:
            return None
        analysis.confidence = 0
        return self._ask_for_name(analysis, filters, query, session.awaiting_strain_name, options)

    def _exact_turn(self, analysis, cards):
        analysis.specific_strain_names = [c.name for c in cards]
        filters = {"specific_strain_query": True, "reason": "exact",
                   "strain_names": analysis.specific_strain_names}
        return self._checked_named_cards(analysis, cards, filters)

    @staticmethod
    def _ask_for_name(analysis, filters, query="", repeated=False, options=None):
        filters["outcome"] = "name_unresolved"
        if options:
            filters["name_suggestions"] = options
        assist = _enabled("NAME_ASSIST_ENABLED")
        analysis.natural_response = name_clarification(
            analysis.detected_language, options=options, prefix=filters.get("name_prefix"),
            repeated=repeated and assist, numbered=not assist or bool(re.search(r"\d", query)),
        )
        analysis.suggested_follow_ups = options or []
        return _Turn(analysis, [], filters)

    def _specific_turn(self, query, analysis, repeated=False):
        names = analysis.specific_strain_names
        filters = {"specific_strain_query": True, "strain_names": names}
        # Never substitute a different numbered variant or a partial comparison.
        requested = re.findall(r"\d+", query)
        detected = re.findall(r"\d+", " ".join(names))
        request = name_request(query) if len(names) == 1 and _enabled("NAME_ASSIST_ENABLED") else None
        if requested and requested != detected and (request or not (analysis.thc_level or analysis.cbd_level)):
            return self._ask_for_name(analysis, filters, query, repeated)
        cards = self._named_cards(names)
        for card in cards:
            if self._excluded(card, analysis):
                if _enabled("NAME_ASSIST_ENABLED"):
                    return self._unconfirmed(analysis, filters, card, "exclusions")
                return self._ask_for_name(analysis, filters, query, repeated)
        if request:
            if request.flavor:
                analysis.required_flavors = [request.flavor]
            if request.category:
                analysis.detected_category = request.category
            if request.name.casefold() != names[0].casefold() and not self._introduces_new_search_criteria(analysis):
                # The analyzer may have dropped a variant or corrected a typo.
                options = []
                if (cards and requested == detected and not self._base_filters(analysis)
                        and (self._find_mentioned_strain(request.name, cards) is not None
                             or suggestions(request.name, [cards[0].name]))):
                    options.append(cards[0].name)
                return self._ask_for_name(analysis, filters, query, repeated, options)
        if len(cards) != len(names):
            return self._ask_for_name(analysis, filters, query, repeated)
        return self._checked_named_cards(analysis, cards, filters, query)

    def _checked_named_cards(self, analysis, cards, filters, query=""):
        if _enabled("NAME_ASSIST_ENABLED"):
            for card in cards:
                missing = self._missing_criterion(card, analysis, query)
                if missing:
                    return self._unconfirmed(analysis, filters, card, missing)
        return _Turn(analysis, cards, filters,
                     generate=filters.get("reason") != "exact" and not _enabled("CARD_SUMMARIES"))

    @staticmethod
    def _unconfirmed(analysis, filters, card, field):
        filters.update(outcome="criteria_unconfirmed", unconfirmed_field=field)
        analysis.natural_response = criterion_message(analysis.detected_language, card, field)
        analysis.suggested_follow_ups = []
        return _Turn(analysis, [], filters)

    @classmethod
    def _missing_criterion(cls, card, analysis, query):
        bounds = cls._base_filters(analysis)
        if "category" in bounds and card.category != bounds["category"]:
            return "category"
        for field in ("thc", "cbd"):
            value = getattr(card, field)
            if ("min_" + field in bounds and (value is None or value < bounds["min_" + field])
                    or "max_" + field in bounds and (value is None or value > bounds["max_" + field])):
                return field
        for field, terms in (("flavors", analysis.required_flavors), ("feelings", analysis.required_effects),
                             ("helps_with", analysis.required_helps_with), ("terpenes", analysis.required_terpenes)):
            if not terms:
                continue
            labels = {name for tag in getattr(card, field) for name in tag_names(tag)}
            # Fuzzy taxonomy matches and substring hits cannot prove an exact card's attributes.
            wanted = cls._attribute_aliases(terms, field)
            if field == "flavors":
                labels = {flavor_key(name) for name in labels}
                wanted = [flavor_key(term) for term in wanted]
            if field == "terpenes":
                wanted = [canonical_taxonomy_name("Terpene", name) for name in wanted]
            matches = [term.strip().casefold() in labels for term in wanted if term.strip()]
            alternatives = _ALTERNATIVE.search(_EXCLUSION.split(query, maxsplit=1)[0])
            if not matches or not (any(matches) if alternatives else all(matches)):
                return field
        return None

    @staticmethod
    def _missing_selection(analysis):
        analysis.natural_response = (
            "No puedo identificar esa selección. ¿Qué variedades quieres consultar?"
            if analysis.detected_language == "es" else
            "I can’t identify that selection. Which strains did you mean?"
        )
        analysis.suggested_follow_ups = []
        return _Turn(analysis, [], {"is_follow_up": True, "outcome": "selection_unresolved"})

    def _related_flavor(self, query, analysis, intent, previous, context):
        # An alternative is text only. Preserve the actual list, positions and
        # search context until the user chooses to change the requirement.
        if not requests_citrus_note(query, analysis, intent):
            return ""
        try:
            prior = QueryAnalysis(natural_response=".", **{
                k: context[k] for k in ("excluded_flavors", "excluded_feelings", "exclude_negatives")
                if context and context.get(k)
            })
        except ValueError:
            return ""
        if any(flavor_key(term) == "citrus" for a in (analysis, prior) for term in a.excluded_flavors or []):
            return ""
        other = analysis.model_copy(update={"required_flavors": None})
        eligible = [card for card in previous
                    if not self._excluded(card, prior) and not self._excluded(card, other)
                    and not self._missing_criterion(card, other, query)]
        return related_citrus_note(eligible, analysis.detected_language)

    def _follow_up(self, query, analysis, previous, scoped=False, context=None):
        if _enabled("NAME_ASSIST_ENABLED") and len(analysis.specific_strain_names or []) <= 1:
            request = name_request(query)
            if (request and (request.flavor or request.category)
                    and self._resolve_strains_in_session([request.name], previous)):
                # The analyzer can label an explicit requirement as a description.
                analysis.specific_strain_names = [request.name]
                return None
            if (request and analysis.specific_strain_name
                    and request.name.casefold() != analysis.specific_strain_name.casefold()):
                return None  # Check for a shortened or differently numbered variant.
            if (analysis.specific_strain_name and self._base_filters(analysis)
                    and not (analysis.follow_up_intent and analysis.follow_up_intent.action in {"compare", "sort"})):
                return None
        similar = ("similar", "like this", "like these", "more like", "same kind", "alike")
        if not scoped and (self._introduces_new_search_criteria(analysis) or (
            len(previous) <= 1 and any(k in query.lower() for k in similar)
        )):
            analysis.is_follow_up = False
            return None

        names = analysis.specific_strain_names
        if names:
            resolved = self._resolve_strains_in_session(names, previous)
            if len(resolved) != len(names):
                analysis.is_follow_up = False
                analysis.follow_up_intent = None
                return None
            previous = resolved

        intent = analysis.follow_up_intent or detect_follow_up_intent_keywords(query)
        if intent.field:
            intent.field = intent.field.lower()
        if _enabled("CONTEXTUAL_ANSWERS_ENABLED"):
            # Positions refer to the displayed order, before narrowing or ranking.
            if intent.strain_indices and not names:
                indices = list(dict.fromkeys(intent.strain_indices))
                if any(i < 0 or i >= len(previous) for i in indices):
                    return self._missing_selection(analysis)
                previous = [previous[i] for i in indices]
            if intent.action == "select" and not (names or intent.strain_indices):
                if not scoped:
                    return self._missing_selection(analysis)
                # "Which of these fits me?" asks the assistant to choose from the list.
                intent = FollowUpIntent(action="describe")
            if scoped:
                matches = []
                for card in previous:
                    missing = ("exclusions" if self._excluded(card, analysis)
                               else self._missing_criterion(card, analysis, query))
                    if not missing:
                        matches.append(card)
                if not matches:
                    if not intent.strain_indices and not names:
                        hint = self._related_flavor(query, analysis, intent, previous, context)
                        if hint:
                            analysis.natural_response = hint
                            analysis.suggested_follow_ups = []
                            return _Turn(analysis, [], {"is_follow_up": True, "outcome": "no_matches",
                                                        "related_flavor": True})
                    if len(previous) == 1:
                        analysis.natural_response = criterion_message(analysis.detected_language, previous[0], missing)
                    else:
                        analysis.natural_response = (
                            "No puedo confirmar esos requisitos en la lista anterior. ¿Qué requisito prefieres cambiar?"
                            if analysis.detected_language == "es" else
                            "I can’t confirm those requirements in the previous list. Which requirement could change?"
                        )
                    return _Turn(analysis, [], {"is_follow_up": True, "outcome": "no_matches"})
                previous = matches
            if intent.action == "select":
                intent = intent.model_copy(update={"strain_indices": list(range(len(previous)))})
        if names and len(names) > 1 and intent.action not in ("sort", "compare"):
            return _Turn(analysis, previous, {
                "is_follow_up": True, "specific_strain_query": True, "strain_names": names,
            }, generate=not _enabled("CARD_SUMMARIES"))
        descriptive = intent.action == "describe"
        if descriptive and not names and not intent.strain_indices:
            idx = self._find_mentioned_strain(query, previous)
            if idx is not None:
                intent = FollowUpIntent(action="select", strain_indices=[idx])
        precise = (intent.action == "filter" and intent.field == "category"
                   or (intent.action == "select" and not descriptive)
                   or (intent.action in ("sort", "compare") and intent.field in {"thc", "cbd", "cbg"}))
        cards, text = self.follow_up_executor.execute(intent, previous, analysis.detected_language)
        analysis.natural_response = text
        filters = {"is_follow_up": True, "deterministic_executor": precise}
        if names:
            filters["strain_names"] = names
        return _Turn(analysis, cards, filters, generate=bool(cards) and not precise)

    @staticmethod
    def _base_filters(analysis):
        filters = {}
        if analysis.detected_category:
            filters["category"] = analysis.detected_category
        for field, low, high in (("thc", 10, 20), ("cbd", 3, 7)):
            level = getattr(analysis, field + "_level")
            if level in ("low", "medium"):
                filters["max_" + field] = low if level == "low" else high
            if level in ("medium", "high"):
                filters["min_" + field] = low if level == "medium" else high
        return filters

    def _candidates(self, analysis, filters, query_text=""):
        filters.update(self._base_filters(analysis))
        query = self.filter_factory.create_from_params(filters).apply(
            self.repository.db.query(StrainModel)
        )
        fast = _enabled("SQL_RANKING_ENABLED")
        if fast:
            query = query.with_entities(StrainModel.id)
        if self._introduces_new_search_criteria(analysis):
            if fast and _enabled("SQL_TAG_FILTERS_ENABLED"):
                query = self._apply_attribute_filters(query, analysis, filters)
                if not query:
                    return []
            else:
                candidates = self._apply_attribute_filters(query.all(), analysis, filters)
                if not candidates or not fast:
                    return candidates
                query = query.filter(StrainModel.id.in_([s.id for s in candidates]))
            if _enabled("ATTRIBUTE_RANKING_ENABLED") and _requests_combination(query_text):
                query = self.vector_search.prefer_tag_coverage(query, filters)
        return query if fast else query.all()

    async def _ranked_turn(self, query, analysis, run_db):
        filters = {}
        with self._timings.stage("filter_sql"):
            candidates = await run_db(self._candidates, analysis, filters, query)
        cards = []
        if candidates:
            with self._timings.stage("embedding"):
                vector = await self.vector_search.llm.agenerate_embedding(query)
            cards = await run_db(self.vector_search._search_with_embedding, vector, candidates,
                                 analysis.detected_language, 5)
            cards = await self._apply_soft_exclude_post_filter(
                cards, candidates, analysis, run_db, self, vector,
            )
        if not cards:
            filters["outcome"] = "no_matches"
            analysis.natural_response = (
                "No encontré coincidencias. ¿Qué requisito prefieres cambiar?"
                if analysis.detected_language == "es" else
                "I found no matches. Which requirement would you like to change?"
            )
        return _Turn(analysis, cards, filters, generate=bool(cards))

    # ---- Helper methods used by async pipeline ----

    # Greeting/non-search patterns for fast pre-filtering (avoids ~4s LLM call)
    _GREETING_PATTERNS_EN = {
        "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
        "thanks", "thank you", "bye", "goodbye", "see you", "cheers",
    }
    _GREETING_PATTERNS_ES = {
        "hola", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
        "gracias", "muchas gracias", "adios", "adiós", "hasta luego", "chao",
    }
    _HELP_PATTERNS_EN = {"what can you do", "how can you help", "help me", "what do you do"}
    _HELP_PATTERNS_ES = {"que puedes hacer", "qué puedes hacer", "como me ayudas", "cómo me ayudas", "ayudame", "ayúdame"}
    _CHITCHAT_PATTERNS = {"how are you", "como estas", "cómo estás", "what's up", "que tal", "qué tal"}

    def _try_quick_response(self, query: str, language: str) -> Optional[Dict[str, Any]]:
        """
        Fast keyword-based pre-filter for obvious non-search queries.
        Returns a response dict if matched, None otherwise (falls through to LLM).
        Only matches clear, unambiguous non-search patterns.
        """
        if not query:
            return {"response": self._security_fallback(language),
                    "follow_ups": self._security_follow_ups(language), "reason": "security"}
        message = commerce_response(query, language)
        if message:
            return {"response": message, "follow_ups": [], "reason": "commerce"}
        q = query.lower().strip().rstrip("!?.,:;")

        # Check greetings
        if q in self._GREETING_PATTERNS_EN or q in self._GREETING_PATTERNS_ES:
            if language == "es":
                return {
                    "response": "¡Hola! Soy tu budtender virtual. Puedo ayudarte a encontrar la cepa perfecta según tus necesidades: para dormir, energía, dolor, o cualquier efecto que busques. ¿Qué estás buscando?",
                    "follow_ups": ["Cepas para dormir", "Sativas energéticas", "Alto CBD para dolor"],
                }
            return {
                "response": "Hi there! I'm your virtual budtender. I can help you find the perfect strain based on your needs: sleep, energy, pain relief, or any specific effects. What are you looking for?",
                "follow_ups": ["Strains for sleep", "Energetic sativas", "High CBD for pain"],
            }

        # Check help requests
        if q in self._HELP_PATTERNS_EN or q in self._HELP_PATTERNS_ES:
            if language == "es":
                return {
                    "response": "Puedo ayudarte a encontrar cepas de cannabis según tus preferencias. Dime qué efectos buscas (relajación, energía, creatividad), para qué condición (dolor, insomnio, ansiedad), o qué tipo prefieres (indica, sativa, híbrido).",
                    "follow_ups": ["Indica para relajar", "Sativa para energía", "Alto CBD medicinal"],
                }
            return {
                "response": "I can help you find cannabis strains based on your preferences. Tell me what effects you're looking for (relaxation, energy, creativity), what condition (pain, insomnia, anxiety), or what type you prefer (indica, sativa, hybrid).",
                "follow_ups": ["Indica for relaxation", "Sativa for energy", "High CBD medical"],
            }

        # Check chitchat
        if q in self._CHITCHAT_PATTERNS:
            if language == "es":
                return {
                    "response": "¡Todo bien! Estoy aquí para ayudarte a encontrar la cepa ideal. ¿Qué estás buscando hoy?",
                    "follow_ups": ["Cepas para dormir", "Algo energético", "Recomendaciones populares"],
                }
            return {
                "response": "I'm doing great! I'm here to help you find your ideal strain. What are you looking for today?",
                "follow_ups": ["Strains for sleep", "Something energetic", "Popular recommendations"],
            }

        return None

    @staticmethod
    def _excluded(card, analysis):
        return SmartRAGService._violates_excludes(
            card, analysis.excluded_feelings, analysis.excluded_flavors,
            getattr(analysis, "exclude_negatives", None),
        )

    @staticmethod
    def _violates_excludes(strain, excluded_feelings, excluded_flavors, negatives=None) -> bool:
        """Return True if `strain` carries any excluded feeling/flavor.

        Case-insensitive substring match (`'sleepy'` matches `'Sleepy'`) over all
        localized name columns (`name`, `name_en`, `name_es`) so a Spanish-only
        analyzer extraction (`'somnoliento'`) still matches a strain whose
        canonical `name` is the English form. Mirrors the column set the SQL
        attribute filter uses (`Feeling.name_en | name_es | name` ILIKE).
        Empty or missing names on either side are skipped so they cannot trigger
        a false positive via empty-string-substring semantics.
        """
        # A side effect can be classified as an unwanted feeling, and legacy
        # records can have it on either relation. Never inspect helps_with here.
        terms = _excluded_effect_terms([*(excluded_feelings or []), *(negatives or [])])
        flavors_lower = [s.strip().lower() for s in (excluded_flavors or []) if s and s.strip()]

        def _matches_any(taxonomy_item, exclude_terms_lower) -> bool:
            for col in ("name", "name_en", "name_es"):
                value = getattr(taxonomy_item, col, None)
                if not value:
                    continue
                vlow = str(value).strip().lower()
                if not vlow:
                    continue
                if any(ef in vlow or vlow in ef for ef in exclude_terms_lower):
                    return True
            return False

        if terms:
            for relation in ("feelings", "negatives"):
                if any(_matches_any(tag, terms) for tag in (getattr(strain, relation, None) or [])):
                    return True
        if flavors_lower:
            excluded_keys = {flavor_key(term) for term in flavors_lower}
            for f in (strain.flavors or []):
                if _matches_any(f, flavors_lower) or any(flavor_key(n) in excluded_keys for n in tag_names(f)):
                    return True
        return False

    async def _apply_soft_exclude_post_filter(
        self,
        result_strains: list,
        candidates: list,
        analysis,
        run_db,
        db_svc,
        query_embedding,
        target_count: int = 5,
        wider_pool_size: int = 20,
    ) -> list:
        """Drop strains in `result_strains` that violate excluded_feelings/excluded_flavors.

        If the surviving count drops below `target_count` and exclusions are present,
        re-fetch a wider vector-search pool from `candidates`, filter again, and top up.
        Triggers only when analysis has at least one exclusion — otherwise no-op.

        This guards the result against `attribute_fallback` paths where the SQL
        attribute filter was bypassed (filters were too strict and zeroed candidates,
        falling back to category/THC/CBD-only). In that case vector search may surface
        items the user explicitly negated.
        """
        if not (analysis.excluded_feelings or analysis.excluded_flavors
                or getattr(analysis, "exclude_negatives", None)):
            return result_strains

        original_count = len(result_strains)
        cleaned = [
            s for s in result_strains
            if not self._excluded(s, analysis)
        ]
        dropped = original_count - len(cleaned)
        if dropped:
            logger.info(f"Soft post-filter dropped {dropped}/{original_count} strain(s) violating excludes")

        if len(cleaned) >= target_count or not candidates or query_embedding is None:
            return cleaned

        # Re-fetch wider pool and top up.
        try:
            wider = await run_db(
                db_svc.vector_search._search_with_embedding,
                query_embedding, candidates, analysis.detected_language, wider_pool_size,
            )
        except Exception as e:
            logger.warning("Wider fetch failed (%s)", type(e).__name__)
            return cleaned

        seen_ids = {s.id for s in cleaned}
        for s in wider:
            if len(cleaned) >= target_count:
                break
            if s.id in seen_ids:
                continue
            if self._excluded(s, analysis):
                continue
            cleaned.append(s)
            seen_ids.add(s.id)

        if len(cleaned) < target_count:
            logger.info(
                f"Soft post-filter: only {len(cleaned)} strains left after wider re-fetch "
                f"(target={target_count}); accepting fewer rather than relax excludes"
            )
        return cleaned

    @staticmethod
    def _attribute_aliases(user_inputs, taxonomy_field):
        aliases = {
            "helps_with": {"dormir": "Insomnia", "sueño": "Insomnia", "sleep": "Insomnia",
                           "dolor crónico": "Pain", "chronic pain": "Pain"},
            "feelings": _FEELING_ALIASES,
            "negatives": _NEGATIVE_ALIASES,
            "flavors": {"cítrico": "citrus", "terrosa": "earthy"},
        }.get(taxonomy_field, {})
        return [aliases.get(value.strip().lower(), value) for value in user_inputs]

    def _resolve_to_db_values(
        self,
        user_inputs: List[str],
        taxonomy_field: str,
        language: str = "es"
    ) -> List[str]:
        """
        Resolve user inputs to actual DB values using fuzzy matching

        Args:
            user_inputs: User's input values (may have typos or variations)
            taxonomy_field: Field name (flavors, feelings, helps_with, negatives, terpenes)
            language: Language for matching ("en" or "es")

        Returns:
            List of matched DB values

        Example:
            ["mint", "tropicas"] → ["menthol", "tropical"] (using trigram similarity)
        """
        if not user_inputs:
            return []

        # SQL checks both language columns. Prefer known bilingual aliases over
        # a weak trigram guess against only the current locale.
        user_inputs = self._attribute_aliases(user_inputs, taxonomy_field)

        if not self.fuzzy_matcher:
            # Fallback: return inputs as-is (ILIKE will be used)
            logger.debug(f"FuzzyMatcher not available - using inputs as-is for {taxonomy_field}")
            return user_inputs

        taxonomy = self.taxonomy_cache.get_taxonomy(language)
        other_language = "es" if language == "en" else "en"
        other = self.taxonomy_cache.get_taxonomy(other_language)
        db_candidates = list(dict.fromkeys(
            taxonomy.get(taxonomy_field, []) + other.get(taxonomy_field, [])
        ))

        if not db_candidates:
            logger.warning(f"No DB candidates for {taxonomy_field}")
            return user_inputs

        # Use fuzzy matcher to resolve each user input
        resolved = []
        exact = {value.casefold(): value for value in db_candidates}
        for user_input in user_inputs:
            if user_input.casefold() in exact:
                resolved.append(exact[user_input.casefold()])
                continue
            matches = self.fuzzy_matcher.match(
                user_input=user_input,
                candidates=db_candidates,
                threshold=0.3
            )

            if matches:
                # Take top match
                best_match = matches[0]
                resolved.append(best_match.matched_value)
            else:
                resolved.append(user_input)

        return resolved

    def _filter_tags(self, candidates, *matches, exclude=False):
        """Match any of the supplied relations, without multiplying candidate rows."""
        if isinstance(candidates, Query):
            # Uncorrelated sets keep PostgreSQL from repeating the text comparisons
            # for each strain, especially for exclusions across multiple relations.
            conditions = []
            for relation, predicate in matches:
                links = relation.property.secondary
                if links is None:  # single dominant terpene
                    conditions.append(relation.has(predicate))
                    continue
                ids = (select(links.c.strain_id).select_from(links)
                       .join(relation.property.mapper.class_)
                       .where(links.c.strain_id.is_not(None), predicate))
                conditions.append(StrainModel.id.in_(ids))
            match = or_(*conditions)
            query = candidates.filter(~match if exclude else match)
            # Preserve the first empty filter and skip further work (including
            # embeddings). Only one ID crosses the wire per filter group.
            with self._timings.stage("filter_probe"):
                return query if query.first() is not None else []

        # Rollback path for the materialized ranker or when SQL tag filters are off.
        candidate_ids = [s.id for s in candidates]
        matched_ids = set()
        for relation, predicate in matches:
            rows = self.repository.db.query(StrainModel.id).join(relation).filter(
                StrainModel.id.in_(candidate_ids), predicate,
            ).distinct().all()
            matched_ids.update(row[0] for row in rows)
        return [s for s in candidates if (s.id in matched_ids) != exclude]

    def _apply_attribute_filters(self, candidates, analysis: QueryAnalysis, filter_params: dict):
        """Intersect attribute groups. Alternatives within one group are ORed."""
        from app.models.database import Flavor, Feeling, HelpsWith, Negative, Terpene

        language = analysis.detected_language

        def resolve(values, taxonomy):
            with self._timings.stage("resolve_tags"):
                return self._resolve_to_db_values(values, taxonomy, language)

        def labels(model, terms):
            return or_(*(
                column.ilike(f"%{term.lower()}%")
                for term in terms for column in (model.name_en, model.name_es, model.name)
            ))

        for values, taxonomy, key, relation, model in (
            (analysis.required_flavors, "flavors", "flavors", StrainModel.flavors, Flavor),
            (analysis.required_effects, "feelings", "effects", StrainModel.feelings, Feeling),
            (analysis.required_helps_with, "helps_with", "helps_with", StrainModel.helps_with, HelpsWith),
        ):
            if values and candidates:
                terms = resolve(values, taxonomy)
                if terms:
                    filter_params[key] = terms
                    candidates = self._filter_tags(candidates, (relation, labels(model, terms)))

        # A negative may be classified as a feeling or vice versa. Check both
        # relations before LIMIT, preserving raw exclusions as well as aliases.
        excluded = set()
        for key, taxonomy in (("exclude_negatives", "negatives"), ("excluded_feelings", "feelings")):
            raw = [v.strip() for v in (getattr(analysis, key) or []) if v.strip()]
            if raw and candidates:
                resolved = resolve(raw, taxonomy)
                filter_params[key] = resolved
                excluded.update(_excluded_effect_terms([*raw, *resolved]))

        if excluded:
            def blocked(model):
                return or_(*(
                    column.icontains(term, autoescape=True)
                    for term in sorted(excluded) for column in (model.name_en, model.name_es, model.name)
                ))

            candidates = self._filter_tags(
                candidates, (StrainModel.negatives, blocked(Negative)),
                (StrainModel.feelings, blocked(Feeling)), exclude=True,
            )

        if analysis.excluded_flavors and candidates:
            terms = resolve(analysis.excluded_flavors, "flavors")
            if terms:
                filter_params["excluded_flavors"] = terms
                candidates = self._filter_tags(
                    candidates, (StrainModel.flavors, labels(Flavor, terms)), exclude=True,
                )

        if analysis.required_terpenes and candidates:
            terms = resolve(analysis.required_terpenes, "terpenes")
            if terms:
                filter_params["terpenes"] = terms
                condition = or_(*(Terpene.name.ilike(f"%{term.lower()}%") for term in terms))
                candidates = self._filter_tags(
                    candidates, (StrainModel.dominant_terpene, condition),
                    (StrainModel.other_terpenes, condition),
                )
        return candidates

    def _build_session_context(self, session: ConversationSession) -> Dict[str, Any]:
        """Build minimal session context for streamlined analyzer"""

        context = {
            'detected_language': session.detected_language or 'es',
            'conversation_history': []
        }

        # Add recent conversation history
        if session.conversation_history:
            context['conversation_history'] = [
                {
                    'query': entry.get('query', ''),
                    'response': entry.get('response', '')[:100]  # Truncate
                }
                for entry in session.conversation_history[-3:]  # Last 3 entries
            ]

        return context

    def _get_session_strains(self, session: ConversationSession) -> List[Strain]:
        """Get strains from most recent session recommendation"""

        # Use built-in method from session model
        strain_ids = session.get_last_strains()

        if not strain_ids:
            return []

        return self.vector_search.load_cards(strain_ids)

    @staticmethod
    def _introduces_new_search_criteria(analysis: QueryAnalysis) -> bool:
        """Return True if the analyzer extracted any criterion that should make
        the query a new search rather than a follow-up against session strains.

        Single source of truth for the follow-up override gate, used by both the
        blocking and streaming paths so they cannot drift apart.
        """
        return bool(
            analysis.required_effects
            or analysis.required_flavors
            or analysis.required_terpenes
            or analysis.required_helps_with
            or analysis.exclude_negatives
            or analysis.excluded_feelings
            or analysis.excluded_flavors
        )

    @staticmethod
    def _inherit_search_context_into(analysis: QueryAnalysis, ctx: Dict[str, Any]) -> None:
        """Copy positive criteria from `ctx` into `analysis` and merge user-provided
        excluded_* on top (without overwriting when the user explicitly set new
        exclusions in this turn).

        Used by both blocking and streaming paths so inheritance rules stay
        symmetric. Mutates `analysis` in place.
        """
        if ctx.get('detected_category'):
            analysis.detected_category = ctx['detected_category']
        if ctx.get('required_helps_with'):
            analysis.required_helps_with = ctx['required_helps_with']
        if ctx.get('required_effects'):
            analysis.required_effects = ctx['required_effects']
        if ctx.get('required_flavors'):
            analysis.required_flavors = ctx['required_flavors']
        if ctx.get('required_terpenes'):
            analysis.required_terpenes = ctx['required_terpenes']
        # Excluded_* are preserved if the user already provided new ones this turn —
        # otherwise inherited from session context.
        if ctx.get('exclude_negatives') and not analysis.exclude_negatives:
            analysis.exclude_negatives = ctx['exclude_negatives']
        if ctx.get('excluded_feelings') and not analysis.excluded_feelings:
            analysis.excluded_feelings = ctx['excluded_feelings']
        if ctx.get('excluded_flavors') and not analysis.excluded_flavors:
            analysis.excluded_flavors = ctx['excluded_flavors']
        if ctx.get('thc_level'):
            analysis.thc_level = ctx['thc_level']
        if ctx.get('cbd_level'):
            analysis.cbd_level = ctx['cbd_level']

    @staticmethod
    def _should_inherit_search_context(query: str, analysis: QueryAnalysis) -> bool:
        """Return True if query is asking for more/alternative options without providing new criteria."""
        import re
        # If LLM already extracted specific criteria, no inheritance needed
        if any([
            analysis.required_helps_with,
            analysis.required_effects,
            analysis.required_flavors,
            analysis.required_terpenes,
            analysis.thc_level,
            analysis.cbd_level,
            analysis.detected_category,
            analysis.specific_strain_names,
        ]):
            return False
        _expand_re = re.compile(
            r'\b(otras?\s+opciones?|more\s+options?|other\s+options?|m[aá]s\s+opciones?'
            r'|alternativas?|alternatives?|algo\s+m[aá]s|something\s+else'
            r'|dame\s+m[aá]s|show\s+me\s+more|hay\s+m[aá]s|are\s+there\s+more'
            r'|m[aá]s\s+alternativas?|otras?\s+alternativas?'
            r'|more\s+suggestions?|otras?\s+sugerencias?)\b',
            re.IGNORECASE
        )
        return bool(_expand_re.search(query))

    def _update_session_streamlined(
        self,
        session: ConversationSession,
        query: str,
        analysis: QueryAnalysis,
        strains: List[Strain]
    ):
        """Update session after streamlined processing"""

        # Update language
        if analysis.detected_language:
            session.detected_language = analysis.detected_language

        # Add strains to history
        if strains:
            strain_ids = [s.id for s in strains]
            session.add_strain_recommendation(strain_ids)
            logger.info(f"Added {len(strain_ids)} strains to session history")

        # Save search context for "otras opciones" / "more options" inheritance
        if analysis.is_search_query and strains:
            search_ctx = {k: getattr(analysis, k) for k in _SEARCH_FIELDS if getattr(analysis, k)}
            if analysis.is_follow_up and session.last_search_context and _enabled("CONTEXTUAL_ANSWERS_ENABLED"):
                # A narrower look at the same results preserves the original goals.
                search_ctx = {**session.last_search_context, **search_ctx}
            if search_ctx or not analysis.is_follow_up:
                session.last_search_context = search_ctx or None

        # Scrub leaked system prompt fragments before persisting
        response_to_save = self._sanitize_user_visible_text(
            analysis.natural_response,
            analysis.detected_language,
        )

        # Add conversation entry
        session.add_conversation_entry(
            query=query,
            response=response_to_save,
            intent=analysis.detected_category or 'search'
        )

        # Update activity
        session.update_activity()

    def _build_streamlined_response(
        self,
        analysis: QueryAnalysis,
        strains: List[Strain],
        session: ConversationSession,
        filters_applied: Dict[str, Any]
    ) -> ChatResponse:
        """Build response for streamlined processing"""

        # Substitute placeholders with real strain names
        response_text = self._substitute_strain_placeholders(analysis.natural_response, strains)

        response_text = self._sanitize_user_visible_text(
            response_text,
            analysis.detected_language,
        )

        # Build compact strains
        compact_strains = self._build_compact_strains(strains, language=analysis.detected_language)
        reason = filters_applied.get("reason")
        contextual = _enabled("CONTEXTUAL_ANSWERS_ENABLED")
        if filters_applied.get("side_effect_summary"):
            notice = (
                "He filtrado las fichas que mencionan los efectos adversos que quieres evitar. "
                "Los datos pueden estar incompletos y cada persona puede reaccionar de forma distinta."
                if analysis.detected_language == "es" else
                "I filtered out entries that list the side effects you want to avoid. "
                "Reports can be incomplete, and individual reactions vary."
            )
            named = filters_applied.get("specific_strain_query")
            why = ""
            if contextual and not named:
                why = explain_matches(
                    strains[:2], analysis.detected_language,
                    self._attribute_aliases(analysis.required_flavors or [], "flavors"),
                    self._attribute_aliases(analysis.required_effects or [], "feelings"),
                )
            facts = why or self._card_summary(compact_strains if named else compact_strains[:2],
                                              analysis.detected_language)
            response_text = notice + "\n\n" + facts
        elif filters_applied.get("fact"):
            response_text = answer_facts(compact_strains, filters_applied["fact"], analysis.detected_language)
        elif len(compact_strains) == 1 and reason == "exact" and contextual:
            response_text = profile(compact_strains[0], analysis.detected_language)
        elif strains and (reason in {"language_switch", "exact"}
                          or (filters_applied.get("specific_strain_query") and _enabled("CARD_SUMMARIES"))):
            response_text = self._card_summary(compact_strains, analysis.detected_language)

        response_filters = dict(filters_applied)
        response_filters.setdefault("is_search_query", analysis.is_search_query)
        response_filters.setdefault("is_off_topic", analysis.is_off_topic)

        if analysis.failure_reason:
            source = "fallback"
            response_filters["reason"] = "analysis_unavailable"
        elif analysis.recovered:
            source = "recovered"
        elif response_filters.get("reason") in (
            "quick_pre_filter", "commerce", "security", "exact", "language_switch", "catalog_unavailable",
            "preset", "name_lookup", "session_action",
        ):
            source = "local"
        else:
            source = "cache" if analysis.cache_hit else "provider"
        response_filters["analysis_source"] = source
        ANALYSIS_RESULTS.labels(source, analysis.failure_reason or "ok").inc()

        # Quick actions
        if compact_strains and contextual:
            has_preferences = bool((analysis.is_follow_up and session.last_search_context)
                                   or any(getattr(analysis, k) for k in _SEARCH_FIELDS))
            choices = action_choices(compact_strains, analysis.detected_language, has_preferences)
            more = "Buscar más opciones" if analysis.detected_language == "es" else "Find more options"
            quick_actions = [*choices, more][:4]
        else:
            quick_actions = analysis.suggested_follow_ups or self._generate_contextual_actions(
                strains, analysis.detected_language, session
            )

        return ChatResponse(
            response=response_text,
            recommended_strains=compact_strains,
            detected_intent=analysis.detected_category or 'search',
            filters_applied=response_filters,
            session_id=session.session_id,
            query_type='streamlined_search',
            language=analysis.detected_language,
            confidence=analysis.confidence,
            quick_actions=quick_actions,
            is_restored=session.is_restored,
            warnings=["search_unavailable"] if filters_applied.get("outcome") == "search_unavailable" else None,
            is_fallback=bool(analysis.failure_reason)
        )

    def _build_compact_strains(self, strains: List[Strain], language: Optional[str] = None) -> List[CompactStrain]:
        """Создание компактных объектов сортов для UI (с учётом языка EN/ES)"""

        lang = language if language in ("en", "es") else "en"

        compact_strains = []
        for strain in strains:
            # Очистка имени
            clean_name = strain.name.split(' | ')[0] if strain.name else strain.name

            feelings = []
            for f in (strain.feelings or []):
                feeling_name = localized_name(f, lang)
                if feeling_name:
                    feelings.append(CompactFeeling(name=feeling_name))

            helps_with = []
            for h in (strain.helps_with or []):
                helps_name = localized_name(h, lang)
                if helps_name:
                    helps_with.append(CompactHelpsWith(name=helps_name))

            negatives = []
            for n in (strain.negatives or []):
                negative_name = localized_name(n, lang)
                if negative_name:
                    negatives.append(CompactNegative(name=negative_name))

            flavors = []
            for fl in (strain.flavors or []):
                flavor_name = localized_name(fl, lang)
                if flavor_name:
                    flavors.append(CompactFlavor(name=flavor_name))
            
            compact_strain = CompactStrain(
                id=strain.id,
                name=clean_name,
                cbd=strain.cbd,
                thc=strain.thc,
                cbg=strain.cbg,
                category=strain.category,
                slug=strain.slug,
                url=self._build_strain_url(strain.slug or ""),
                feelings=feelings,
                helps_with=helps_with,
                negatives=negatives,
                flavors=flavors,
                terpenes=[CompactTerpene(name=t.name) for t in (strain.terpenes or []) if getattr(t, "name", None)]
            )
            compact_strains.append(compact_strain)
        
        return compact_strains

    def _substitute_strain_placeholders(self, response_text: str, strains: List[Strain]) -> str:
        """Заменяет плейсхолдеры [strain_name], [Strain Name] на реальные названия сортов"""
        
        if not strains or not response_text:
            return response_text
        
        # Получаем первый сорт как основной для замены
        primary_strain = strains[0]
        primary_name = primary_strain.name.split(' | ')[0] if primary_strain.name else "Unknown"
        
        # Паттерны плейсхолдеров для замены
        placeholders = [
            "[strain_name]", "[Strain Name]", "[strain name]", "[STRAIN_NAME]",
            "[nombre de la cepa]", "[Nombre de la Cepa]", "[NOMBRE DE LA CEPA]",
            "[cepa]", "[Cepa]", "[CEPA]", "[variety]", "[Variety]", "[VARIETY]",
            "Nombre de la variedad", "'Nombre de la variedad'", "[Nombre de la variedad]",
            "nombre de la variedad", "'nombre de la variedad'", "[nombre de la variedad]",
            "Strain Name", "'Strain Name'", "strain name", "'strain name'"
        ]
        
        result_text = response_text
        
        # Заменяем все плейсхолдеры на название первого сорта
        for placeholder in placeholders:
            result_text = result_text.replace(placeholder, primary_name)
        
        # Если есть несколько сортов, добавляем их через запятую для некоторых случаев
        if len(strains) > 1:
            # Ищем конструкции типа "cepas como [strain_name]" и заменяем на список
            strain_names = [s.name.split(' | ')[0] for s in strains[:3]]  # Первые 3 сорта
            strain_list = ", ".join(strain_names)
            
            # Паттерны для множественного числа
            multiple_patterns = [
                f"cepas como {primary_name}",
                f"strains like {primary_name}", 
                f"variedades como {primary_name}",
                f"varieties like {primary_name}"
            ]
            
            for pattern in multiple_patterns:
                if pattern in result_text:
                    replacement = pattern.replace(primary_name, strain_list)
                    result_text = result_text.replace(pattern, replacement)
        
        return result_text
    
    def _build_strain_url(self, strain_slug: Optional[str]) -> Optional[str]:
        """Построение URL для сорта"""
        if not strain_slug:
            return None
        base_url = os.getenv('CANNAMENTE_BASE_URL')
        url_pattern = os.getenv('STRAIN_URL_PATTERN', '/strain/{slug}/')
        return f"{base_url}{url_pattern.format(slug=strain_slug)}"
    
    def _generate_contextual_actions(
        self,
        strains: List[Strain],
        language: str,
        session: ConversationSession
    ) -> List[str]:
        """Генерация контекстных quick actions"""
        
        actions = []
        
        if len(strains) > 1:
            # Действия для множественного выбора
            if language == 'es':
                actions.append("Ver el más potente")
                actions.append("Ver el más suave") 
                actions.append("Comparar efectos")
            else:
                actions.append("Show strongest")
                actions.append("Show mildest")
                actions.append("Compare effects")
        
        # Добавляем опцию поиска новых сортов
        search_action = "Buscar más opciones" if language == 'es' else "Find more options"
        actions.append(search_action)
        
        # Добавляем reset если есть история
        if session.conversation_history:
            reset_action = "Empezar nueva búsqueda" if language == 'es' else "Start new search"
            actions.append(reset_action)
        
        return actions[:4]  # Максимум 4 действия
    
    def _determine_language(self, explicit_language: Optional[str], session: ConversationSession) -> str:
        """
        Determine language with priority:
        1. Explicit language (from geolocation)
        2. Session language
        3. Default to 'es' (Spanish market default)
        """
        # Priority 1: Explicit language from request (geolocation)
        if explicit_language and explicit_language in ['es', 'en']:
            return explicit_language

        # Priority 2: Session language
        if session.detected_language and session.detected_language in ['es', 'en']:
            return session.detected_language

        # Priority 3: Default to Spanish (for Spanish-speaking markets)
        return 'es'
    
