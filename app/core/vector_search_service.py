"""
Vector Search Service - Batch-optimized vector similarity search

Key Features:
- Single batch SQL query for all cosine distances (eliminates N+1 problem)
- ~400ms → ~20-50ms performance improvement
- Works with pre-filtered candidates from category filters
- Supports bilingual embeddings (en/es)

Performance:
- OLD: 20 individual queries × 20ms = 400ms
- NEW: 1 batch query = 20-50ms (8-20x faster)
"""

import asyncio
import logging
from typing import List, Optional, Dict, Any

from sqlalchemy.orm import Query, Session, joinedload, load_only, selectinload
from app.core.metrics import TurnTimings
from sqlalchemy import func, or_, select
from app.models.database import (
    Feeling, Flavor, Strain as StrainModel, strain_feelings_table, strain_flavors_table,
)
from app.core.llm_interface import EmbeddingProvider

logger = logging.getLogger(__name__)


class VectorSearchService:
    """
    Batch-optimized vector similarity search service

    Eliminates N+1 query problem by calculating all cosine distances
    in a single SQL query instead of one query per strain.
    """

    def __init__(self, embedding_provider: EmbeddingProvider, db_session: Session, *, timings=None):
        """
        Args:
            embedding_provider: Provider for generating query embeddings
            db_session: SQLAlchemy database session
        """
        self.llm = embedding_provider  # kept as .llm for backward compat
        self.db = db_session
        self._timings = timings or TurnTimings()

    def search(
        self,
        query: str,
        candidates: List[StrainModel],
        language: str = 'es',
        limit: int = 5
    ) -> List[StrainModel]:
        """
        Perform batch-optimized vector similarity search

        Args:
            query: User's search query
            candidates: Pre-filtered list of candidate strains (from category filter)
            language: Language for embeddings ('en' or 'es')
            limit: Maximum number of results to return

        Returns:
            List of strains ranked by similarity (top N)

        Example:
            >>> service = VectorSearchService(llm, db)
            >>> # Pre-filter by category
            >>> indica_strains = db.query(Strain).filter(Strain.category == 'Indica').all()
            >>> # Vector search within Indica strains
            >>> results = service.search("help me sleep", indica_strains, language='en', limit=5)
        """
        if not candidates:
            logger.warning("No candidate strains provided for vector search")
            return []

        logger.info(f"Vector search: candidates={len(candidates)}, language={language}")

        try:
            # Step 1: Generate query embedding once
            query_embedding = self._generate_query_embedding(query, language)

            # Step 2: Rank by similarity using the embedding
            return self._search_with_embedding(query_embedding, candidates, language, limit)

        except Exception as e:
            logger.error(f"Vector search failed ({type(e).__name__})")
            raise

    async def asearch(
        self,
        query: str,
        candidates: List[StrainModel],
        language: str = 'es',
        limit: int = 5
    ) -> List[StrainModel]:
        """
        Async version of search: uses native async embedding generation,
        then offloads sync DB queries to thread pool.
        """
        if not candidates:
            logger.warning("No candidate strains provided for vector search")
            return []

        logger.info(f"Async vector search: candidates={len(candidates)}, language={language}")

        try:
            # Step 1: Async embedding via LangChain aembed_query
            query_embedding = await self.llm.agenerate_embedding(query)
            if not query_embedding or len(query_embedding) == 0:
                raise ValueError("Empty embedding received from LLM")

            # Step 2: DB queries in thread pool (sync SQLAlchemy)
            return await asyncio.to_thread(
                self._search_with_embedding, query_embedding, candidates, language, limit
            )

        except Exception as e:
            logger.error(f"Async vector search failed ({type(e).__name__})")
            raise

    def _search_with_embedding(
        self,
        query_embedding: List[float],
        candidates: List[StrainModel] | Query,
        language: str,
        limit: int
    ) -> List[StrainModel]:
        """
        Rank candidates by similarity using a pre-computed embedding.

        Shared by both sync search() and async asearch().
        """
        if isinstance(candidates, Query):
            return self.rank_cards(query_embedding, candidates, language, limit)
        ranked_strains = self._batch_calculate_distances(
            query_embedding, candidates, language, limit
        )
        logger.info(f"Vector search completed: found {len(ranked_strains)} strains")
        return ranked_strains

    def load_cards(self, ids: list[int]) -> list[StrainModel]:
        """Hydrate just the selected rows, including everything used after the DB phase."""
        if not ids:
            return []
        s = StrainModel
        with self._timings.stage("cards"):
            rows = self.db.query(s).options(
                load_only(s.id, s.name, s.category, s.slug, s.thc, s.cbd, s.cbg,
                          s.dominant_terpene_id),
                *(selectinload(attr) for attr in (
                    s.feelings, s.helps_with, s.negatives, s.flavors,
                    s.dominant_terpene, s.other_terpenes,
                )),
            ).filter(s.active.is_(True), s.id.in_(ids)).all()
        lookup = {row.id: row for row in rows}
        return [lookup[i] for i in ids if i in lookup]

    @staticmethod
    def prefer_tag_coverage(candidates: Query, filters: dict) -> Query:
        """Prefer more distinct requested tags, then use the existing vector order.

        Aggregate each many-to-many relation separately to avoid multiplying rows.
        Exact labels keep e.g. 'pineapple' from earning a point for 'pine'.
        """
        scores = []
        for key, tag, links, tag_id in (
            ("effects", Feeling, strain_feelings_table, strain_feelings_table.c.feeling_id),
            ("flavors", Flavor, strain_flavors_table, strain_flavors_table.c.flavor_id),
        ):
            terms = sorted({t.strip().lower() for t in filters.get(key, []) if t.strip()})
            if len(terms) < 2:
                continue
            counts = (
                select(links.c.strain_id, func.count(tag_id.distinct()).label("matches"))
                .select_from(links.join(tag, tag_id == tag.id))
                .where(or_(*(func.lower(column).in_(terms) for column in (tag.name, tag.name_en, tag.name_es))))
                .group_by(links.c.strain_id)
                .subquery()
            )
            candidates = candidates.outerjoin(counts, counts.c.strain_id == StrainModel.id)
            scores.append(func.coalesce(counts.c.matches, 0))
        return candidates.order_by(sum(scores).desc()) if scores else candidates

    def rank_cards(self, vector, candidates: Query, language: str, limit: int):
        """Keep filters in SQL and return ID-ordered ties, with missing vectors omitted."""
        s = StrainModel
        field = s.embedding_en if language == "en" else s.embedding_es
        if vector is None or not len(vector):
            raise ValueError("Missing query vector")
        with self._timings.stage("ranking"):
            rows = (candidates.filter(s.active.is_(True), field.isnot(None))
                    .order_by(field.cosine_distance(vector), s.id).limit(limit).all())
        return self.load_cards([row.id for row in rows])

    def _generate_query_embedding(self, query: str, language: str) -> List[float]:
        """
        Generate embedding for user query

        Args:
            query: User's search query
            language: Language hint for embedding model

        Returns:
            Query embedding vector (1536 dimensions for OpenAI)
        """
        try:
            # Use LLM interface to generate embedding
            embedding = self.llm.generate_embedding(query)

            if not embedding or len(embedding) == 0:
                raise ValueError("Empty embedding received from LLM")

            logger.debug(f"Generated query embedding: {len(embedding)} dimensions")
            return embedding

        except Exception as e:
            logger.error(f"Failed to generate query embedding ({type(e).__name__})")
            raise

    def _batch_calculate_distances(
        self,
        query_embedding: List[float],
        candidates: List[StrainModel],
        language: str,
        limit: int
    ) -> List[StrainModel]:
        """
        Calculate cosine distances for all candidates in a SINGLE batch query

        This is the key optimization that eliminates the N+1 problem.
        Instead of N separate queries, we use SQL IN clause to fetch all distances at once.

        Args:
            query_embedding: Query embedding vector
            candidates: List of candidate strains
            language: Language for embedding field selection
            limit: Maximum results to return

        Returns:
            List of strains sorted by similarity (ascending distance)
        """
        # Select appropriate embedding field based on language
        embedding_field_name = 'embedding_en' if language == 'en' else 'embedding_es'
        embedding_field = getattr(StrainModel, embedding_field_name)

        # Extract candidate IDs for filtering
        candidate_ids = [strain.id for strain in candidates]

        if not candidate_ids:
            return []

        # CRITICAL: Single batch query for all distances
        # OLD approach: for strain in candidates: query.filter(id == strain.id) → N queries
        # NEW approach: query.filter(id.in_(all_ids)) → 1 query
        try:
            distance_results = self.db.query(
                StrainModel.id,
                embedding_field.cosine_distance(query_embedding).label('distance')
            ).filter(
                StrainModel.id.in_(candidate_ids)
            ).filter(
                embedding_field.isnot(None)  # Only strains with embeddings
            ).all()

            logger.debug(f"Batch query returned {len(distance_results)} results")

        except Exception as e:
            logger.error(f"Batch distance calculation failed ({type(e).__name__})")
            raise

        # Sort by distance (lower = more similar)
        sorted_results = sorted(distance_results, key=lambda x: x.distance)
        top_results = sorted_results[:limit]

        # Extract top IDs
        top_ids = [result.id for result in top_results]

        if not top_ids:
            return []

        # Load FULL strain data with relationships in ONE query (avoids N+1 problem)
        # This is critical for performance - load all relationships at once
        full_strains = self.db.query(StrainModel).options(
            joinedload(StrainModel.feelings),
            joinedload(StrainModel.helps_with),
            joinedload(StrainModel.negatives),
            joinedload(StrainModel.flavors)
        ).filter(
            StrainModel.id.in_(top_ids)
        ).all()

        # Create lookup map and preserve ranking by distance
        strain_map = {strain.id: strain for strain in full_strains}
        ranked_strains = []

        for result in top_results:
            if result.id in strain_map:
                strain = strain_map[result.id]
                # Attach distance for debugging
                strain._similarity_distance = result.distance
                ranked_strains.append(strain)

        logger.debug(f"Loaded full data for {len(ranked_strains)} strains with relationships")
        return ranked_strains

    def search_with_metadata(
        self,
        query: str,
        candidates: List[StrainModel],
        language: str = 'es',
        limit: int = 5
    ) -> Dict[str, Any]:
        """
        Search with additional metadata about the search process

        Useful for debugging and monitoring search quality.

        Args:
            query: User's search query
            candidates: Pre-filtered list of candidate strains
            language: Language for embeddings
            limit: Maximum results to return

        Returns:
            Dictionary with:
            - strains: List of ranked strains
            - metadata: Search process information

        Example:
            >>> result = service.search_with_metadata("help me sleep", indica_strains)
            >>> print(f"Found {len(result['strains'])} strains")
            >>> print(f"Search took {result['metadata']['duration_ms']}ms")
        """
        import time
        start_time = time.time()

        strains = self.search(query, candidates, language, limit)

        duration_ms = (time.time() - start_time) * 1000

        metadata = {
            'query': query,
            'language': language,
            'candidates_count': len(candidates),
            'results_count': len(strains),
            'duration_ms': round(duration_ms, 2),
            'limit': limit
        }

        # Add similarity distances if available
        if strains and hasattr(strains[0], '_similarity_distance'):
            metadata['similarity_scores'] = [
                {
                    'strain_id': s.id,
                    'strain_name': s.name,
                    'distance': round(s._similarity_distance, 4)
                }
                for s in strains
            ]

        return {
            'strains': strains,
            'metadata': metadata
        }


# ============================================================
# USAGE EXAMPLES (for documentation)
# ============================================================

"""
# Example 1: Simple vector search within category-filtered strains
from app.core.vector_search_service import VectorSearchService
from app.core.category_filter import FilterChain, CategoryFilter
from app.db.database import SessionLocal
from app.models.database import Strain

db = SessionLocal()

# Step 1: Pre-filter by category using SQL
filter_chain = FilterChain()
filter_chain.add(CategoryFilter("Indica"))
category_filtered = filter_chain.apply(db.query(Strain)).all()

# Step 2: Vector search within filtered candidates
vector_service = VectorSearchService(llm_interface, db)
results = vector_service.search(
    query="I need help sleeping",
    candidates=category_filtered,
    language='en',
    limit=5
)

for strain in results:
    print(f"{strain.name} - Similarity: {strain._similarity_distance:.4f}")


# Example 2: Search with metadata for monitoring
result = vector_service.search_with_metadata(
    query="necesito algo relajante",
    candidates=category_filtered,
    language='es',
    limit=10
)

print(f"Found {result['metadata']['results_count']} strains in {result['metadata']['duration_ms']}ms")


# Example 3: Two-stage search (SQL filter + vector search)
from app.core.category_filter import FilterFactory

# Stage 1: SQL filtering (category + THC range)
factory = FilterFactory()
sql_chain = factory.create_from_params({
    "category": "Indica",
    "min_thc": 15
})
sql_filtered = sql_chain.apply(db.query(Strain)).all()
print(f"SQL filtering: {len(sql_filtered)} candidates")

# Stage 2: Vector search for semantic relevance
vector_results = vector_service.search(
    query="strong strain for chronic pain",
    candidates=sql_filtered,
    language='en',
    limit=5
)
print(f"Vector search: {len(vector_results)} final results")


# Example 4: Multilingual search
# English query
en_results = vector_service.search(
    query="energy and focus for work",
    candidates=all_strains,
    language='en',
    limit=5
)

# Spanish query (uses embedding_es)
es_results = vector_service.search(
    query="energía y enfoque para trabajar",
    candidates=all_strains,
    language='es',
    limit=5
)


# Example 5: Performance comparison
import time

# OLD approach (N+1 problem)
start = time.time()
for strain in candidates[:20]:
    distance = db.query(
        Strain.embedding_en.cosine_distance(query_embedding)
    ).filter(Strain.id == strain.id).first()
old_duration = time.time() - start
print(f"OLD: {old_duration * 1000:.2f}ms")  # ~400ms

# NEW approach (batch)
start = time.time()
results = vector_service.search(query, candidates[:20], language='en')
new_duration = time.time() - start
print(f"NEW: {new_duration * 1000:.2f}ms")  # ~20-50ms
print(f"Speedup: {old_duration / new_duration:.1f}x faster")
"""
