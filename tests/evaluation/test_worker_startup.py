"""Worker initialization must leave no open transaction or provider traffic."""
import asyncio
import os
import threading
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import main
from app.core import taxonomy_cache, taxonomy_init
from app.core.metrics import TurnTimings
from app.core.smart_rag_service import SmartRAGService
from scripts import warm_catalog


def test_post_deploy_warmup_can_be_skipped_and_redacts_errors(monkeypatch, capsys):
    read = MagicMock(side_effect=RuntimeError("private connection details"))
    monkeypatch.setattr(warm_catalog, "warm_catalog", read)
    monkeypatch.setenv("WARM_CATALOG_VECTORS", "false")
    assert warm_catalog.main() == 0
    read.assert_not_called()
    monkeypatch.delenv("WARM_CATALOG_VECTORS")
    assert warm_catalog.main() == 1
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "private connection details" not in out


def test_post_deploy_read_is_bounded_and_releases_connection():
    url = os.environ.get("EVAL_CATALOG_DATABASE_URL")
    if not url:
        pytest.skip("Requires an isolated catalog")
    engine = create_engine(url, pool_size=1, max_overflow=0)
    try:
        with engine.begin() as conn:
            conn.execute(text("""
                CREATE TEMP TABLE strains_strain (active boolean, embedding_es vector(2), embedding_en vector(2));
                INSERT INTO pg_temp.strains_strain VALUES
                    (false, '[0,1]', '[0,1]'), (true, NULL, '[1,0]'), (true, '[1,0]', '[0,1]');
            """))
        assert warm_catalog.warm_catalog(engine) == {"es": 1, "en": 2}
        assert engine.pool.checkedout() == 0
        with engine.begin() as conn:
            conn.execute(text("""
                TRUNCATE pg_temp.strains_strain;
                INSERT INTO pg_temp.strains_strain
                SELECT true, '[0,1]', '[1,0]' FROM generate_series(1,6001)
            """))
        assert warm_catalog.warm_catalog(engine) == {"es": 6000, "en": 6000}
        assert engine.pool.checkedout() == 0
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_worker_prepares_clients_off_loop_without_calls(monkeypatch, enabled):
    monkeypatch.setenv("WARM_LLM_CLIENTS", str(enabled))
    monkeypatch.setattr(main, "_warm_taxonomy", lambda: None)
    registry = MagicMock()
    threads = []
    registry.get_default_llm.side_effect = lambda: threads.append(threading.get_ident())
    monkeypatch.setattr(main, "get_llm_registry", lambda: registry)
    async with main.lifespan(main.app):
        assert len(threads) == int(enabled)
        assert threading.get_ident() not in threads
    assert len(registry.mock_calls) == int(enabled)


@pytest.mark.asyncio
async def test_startup_releases_session_on_failure_and_redacts_errors(monkeypatch, caplog):
    db = MagicMock()
    monkeypatch.setattr(main, "SessionLocal", lambda: db)
    monkeypatch.setattr(main, "get_redis", lambda: None)
    monkeypatch.setattr(main, "initialize_taxonomy_system", MagicMock(side_effect=RuntimeError("db details")))
    monkeypatch.setenv("WARM_LLM_CLIENTS", "true")
    monkeypatch.setattr(main, "_warm_llm", MagicMock(side_effect=ValueError("provider details")))
    async with main.lifespan(main.app):
        db.__exit__.assert_called_once()
    assert "RuntimeError" in caplog.text and "ValueError" in caplog.text
    assert "details" not in caplog.text


@pytest.mark.asyncio
async def test_taxonomy_reload_and_concurrent_cache_misses_return_connections(monkeypatch):
    url = os.environ.get("EVAL_CATALOG_DATABASE_URL")
    if not url:
        pytest.skip("Requires an isolated catalog")
    engine = create_engine(url)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(main, "SessionLocal", factory)
    monkeypatch.setattr("app.db.database.SessionLocal", factory)
    monkeypatch.setattr(main, "get_redis", lambda: None)
    monkeypatch.setattr(taxonomy_init, "_taxonomy_system", None)
    monkeypatch.setattr(taxonomy_cache, "_taxonomy_cache_instance", None)
    monkeypatch.setattr("app.core.smart_rag_service.get_llm_registry", MagicMock())

    async def load(language):
        async with SmartRAGService()._db_worker(TurnTimings()) as (service, run_db):
            cache = service.taxonomy_cache
            assert cache is not taxonomy_init.get_taxonomy_system().cache
            assert cache.repository.db is service.repository.db
            return await run_db(cache.get_taxonomy, language)

    try:
        for _ in range(2):
            await asyncio.to_thread(main._warm_taxonomy)
            assert engine.pool.checkedout() == 0
            en, es = await asyncio.gather(load("en"), load("es"))
            assert "Sleepy" in en["feelings"] and "Soñoliento" in es["feelings"]
            assert engine.pool.checkedout() == 0
    finally:
        engine.dispose()
