"""Opt-in PostgreSQL/pgvector checks. All test rows live in a temporary table."""
import os
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.core.category_filter import FilterFactory
from app.core.smart_rag_service import SmartRAGService
from app.core.streamlined_analyzer import QueryAnalysis
from app.core.vector_search_service import VectorSearchService
from app.db.repository import StrainRepository
from app.models.database import Strain
from app.models.session import ConversationSession
from .eval_analysis import _load_catalog_context


@pytest.fixture
def catalog():
    url = os.environ.get("EVAL_CATALOG_DATABASE_URL")
    if not url:
        pytest.skip("Set EVAL_CATALOG_DATABASE_URL to an isolated catalog with pgvector")
    engine = create_engine(url)
    try:
        with engine.connect() as conn, conn.begin() as txn:
            # Shadow the production table name in this connection only.
            conn.execute(text("CREATE TEMP TABLE strains_strain (LIKE public.strains_strain) ON COMMIT DROP"))
            with Session(bind=conn) as db:
                yield db
            txn.rollback()
    finally:
        engine.dispose()


@pytest.mark.parametrize("language,expected", [("en", [1, 3, 2]), ("es", [2, 1, 3])])
def test_order_ties_filters_and_missing_vectors(catalog, language, expected):
    unit = [1.0, 0.0] + [0.0] * (Strain.embedding_en.type.dim - 2)
    other = unit[::-1]
    # Explicit pg_temp schema ensures this can never write to the real catalog.
    statement = text("""
        INSERT INTO pg_temp.strains_strain (id, name, active, category, embedding_en, embedding_es)
        VALUES (:id, 'Example', :active, :category, :en, :es)
    """)
    for i, en, es in [(3, unit, other), (1, unit, other), (2, other, unit),
                      (4, None, None), (5, unit, unit), (6, unit, unit)]:
        catalog.execute(statement, dict(id=i, active=i != 5, category="Sativa" if i == 6 else "Hybrid",
                                        en=str(en) if en else None, es=str(es) if es else None))
    service = VectorSearchService(None, catalog)
    candidates = catalog.query(Strain.id).filter(Strain.category == "Hybrid")
    assert [s.id for s in service.rank_cards(unit, candidates, language, 5)] == expected
    assert [s.id for s in service.rank_cards(unit, candidates, language, 1)] == expected[:1]
    assert service.rank_cards(unit, candidates.filter(Strain.id == 4), language, 5) == []
    with pytest.raises(ValueError):
        service.rank_cards([], candidates, language, 5)


def test_loads_both_locales_without_shared_redis(monkeypatch):
    url = os.environ.get("EVAL_CATALOG_DATABASE_URL")
    if not url:
        pytest.skip("Requires an isolated catalog")
    engine = create_engine(url)
    try:
        monkeypatch.setattr("app.db.database.SessionLocal", lambda: Session(engine))
        context = _load_catalog_context()
        assert "Sleepy" in context.taxonomy_cache.get_taxonomy("en")["feelings"]
        assert "Soñoliento" in context.taxonomy_cache.get_taxonomy("es")["feelings"]
    finally:
        engine.dispose()


def test_local_name_search_uses_active_rows_matching_numbers_and_real_tags(catalog, tagged_catalog):
    if not catalog.scalar(text("SELECT to_regprocedure('similarity(text,text)') IS NOT NULL")):
        pytest.skip("pg_trgm required for the name shortlist")
    catalog.execute(text("""
        UPDATE pg_temp.strains_strain SET name = CASE id
            WHEN 1 THEN 'Cafe Racer' WHEN 2 THEN 'Blue Dream' WHEN 3 THEN 'Racer 12'
            WHEN 4 THEN 'Lemon Tart' WHEN 5 THEN 'Dead Racer' END, active = id <> 5;
    """))
    service = SmartRAGService()
    service.repository = StrainRepository(catalog)
    service.vector_search = VectorSearchService(None, catalog)
    session = ConversationSession(session_id="test")
    for query in ("lemon", "limón", "creative", "relaxation", "sueño", "sleep", "Racer 13"):
        assert service._local_name_turn(query, "en", session) is None
    for query, name in (("racer", "Cafe Racer"), ("Blue Dreem", "Blue Dream")):
        suggested = service._local_name_turn(query, "en", session)
        assert not suggested.cards and suggested.filters["name_suggestions"] == [name]
    assert service._local_name_turn("Cafe Racer con sabor a limón", "es", session).cards[0].id == 1
    missing = service._local_name_turn("Cafe Racer with pine flavor", "en", session)
    assert not missing.cards and missing.filters["unconfirmed_field"] == "flavors"


@pytest.fixture
def tagged_catalog(catalog, monkeypatch):
    """Five active cards. The first is nearest but only a partial match."""
    for table in ("feeling", "flavor", "negative", "strain_feelings", "strain_flavors",
                  "strain_negatives", "strain_helps_with", "strain_other_terpenes"):
        catalog.execute(text(f"CREATE TEMP TABLE strains_{table} (LIKE public.strains_{table}) ON COMMIT DROP"))

    vector = [1.0, 0.0] + [0.0] * (Strain.embedding_en.type.dim - 2)
    for i in range(1, 6):
        value = str(vector if i == 1 else vector[::-1])
        catalog.execute(text("""
            INSERT INTO pg_temp.strains_strain (id, name, active, category, embedding_en, embedding_es)
            VALUES (:i, 'Example', true, 'Hybrid', :value, :value)
        """), dict(i=i, value=value))

    catalog.execute(text("""
        INSERT INTO pg_temp.strains_feeling (id, name, name_en, name_es) VALUES
            (1, 'Creative', 'Creative', 'Creativo'), (2, 'Focused', 'Focused', 'Enfoque');
        INSERT INTO pg_temp.strains_flavor (id, name, name_en, name_es) VALUES
            (1, 'lemon', 'lemon', 'Limón'), (2, 'pine', 'pine', 'Pino'),
            (3, 'pineapple', 'pineapple', 'Piña');
        INSERT INTO pg_temp.strains_negative (id, name, name_en, name_es) VALUES
            (1, 'Dizzy', 'Dizzy', 'Mareado');
        INSERT INTO pg_temp.strains_strain_feelings (id, strain_id, feeling_id) VALUES
            (1,1,1), (2,2,1), (3,2,2), (4,3,2), (5,4,1), (6,4,2), (7,5,1), (8,5,2);
        INSERT INTO pg_temp.strains_strain_flavors (id, strain_id, flavor_id) VALUES
            (1,1,1), (2,1,3), (3,2,1), (4,2,2), (5,3,2), (6,4,1), (7,5,1), (8,5,2);
        INSERT INTO pg_temp.strains_strain_negatives (id, strain_id, negative_id) VALUES (1,2,1);
    """))
    monkeypatch.setenv("SQL_RANKING_ENABLED", "true")
    monkeypatch.setenv("ATTRIBUTE_RANKING_ENABLED", "true")
    service = SmartRAGService()
    service.repository = SimpleNamespace(db=catalog)
    service.filter_factory = FilterFactory()
    service.vector_search = VectorSearchService(None, catalog)

    def rank(query, language="en", **attrs):
        analysis = QueryAnalysis(natural_response=".", detected_language=language, **attrs)
        candidates = service._candidates(analysis, {}, query)
        if not candidates:
            return []
        cards = service.vector_search.rank_cards(vector, candidates, language, 5)
        return [s.id for s in cards]

    return rank


def test_combination_prefers_full_matches_keeps_ties_and_respects_rollback(tagged_catalog, monkeypatch):
    attrs = dict(required_effects=["Creative", "Focused"])
    assert tagged_catalog("creative and focused", **attrs) == [2, 4, 5, 1, 3]
    assert tagged_catalog("creative or focused", **attrs) == [1, 2, 3, 4, 5]
    assert tagged_catalog("creative and focused", **attrs, excluded_feelings=["Dizzy"]) == [4, 5, 1, 3]
    monkeypatch.setenv("ATTRIBUTE_RANKING_ENABLED", "false")
    assert tagged_catalog("creative and focused", **attrs, excluded_feelings=["Dizzy"]) == [1, 3, 4, 5]


def test_spanish_flavors_and_cross_relation_exclusion_before_limit(tagged_catalog):
    attrs = dict(required_flavors=["Limón", "Pino"])
    assert tagged_catalog("limón y pino", "es", **attrs) == [2, 5, 1, 3, 4]
    assert tagged_catalog("limón o pino", "es", **attrs) == [1, 2, 3, 4, 5]
    assert tagged_catalog("limón y pino sin mareos", "es", **attrs, excluded_feelings=["mareos"]) == [5, 1, 3, 4]
    assert tagged_catalog("limón y pino", "es", **attrs, required_effects=["Creative", "Focused"]) == [
        2, 5, 4, 1, 3
    ]


@pytest.mark.parametrize("sql_tags", ["true", "false"])
def test_exclusions_and_empty_intersection_match_rollback(tagged_catalog, monkeypatch, sql_tags):
    monkeypatch.setenv("SQL_TAG_FILTERS_ENABLED", sql_tags)
    assert tagged_catalog("foco sin limón", "es", required_effects=["Enfoque"],
                          excluded_flavors=["Limón"]) == [3]
    assert tagged_catalog("creative without dizziness", required_effects=["Creative"],
                          excluded_feelings=["Dizzy"]) == [1, 4, 5]
    assert tagged_catalog("creative without focus", required_effects=["Creative"],
                          exclude_negatives=["Focused"]) == [1]
    assert tagged_catalog("creative without creativity", required_effects=["Creative"],
                          excluded_feelings=["Creative"]) == []


def test_sql_tag_probes_bound_rows_and_stop_at_first_empty_group(catalog, tagged_catalog, monkeypatch):
    from sqlalchemy import event

    monkeypatch.setenv("SQL_TAG_FILTERS_ENABLED", "true")
    connection = catalog.connection()
    reads = []

    def observe(conn, cursor, statement, params, context, executemany):
        reads.append(cursor.rowcount)

    event.listen(connection, "after_cursor_execute", observe)
    try:
        service = SmartRAGService()
        service.repository = SimpleNamespace(db=catalog)
        service.filter_factory = FilterFactory()
        analysis = QueryAnalysis(natural_response=".", required_flavors=["lemon"],
                                 required_effects=["unknown"], required_helps_with=["Pain"])
        filters = {}
        assert service._candidates(analysis, filters) == []
        assert reads == [1, 0]
        assert filters == {"flavors": ["lemon"], "effects": ["unknown"]}
    finally:
        event.remove(connection, "after_cursor_execute", observe)
