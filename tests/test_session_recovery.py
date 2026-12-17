"""Lock ownership and replay must work with Redis transactions and expiry."""

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
import redis.asyncio as redis

from app.core import session_manager as sessions
from app.models.session import ConversationSession


@pytest_asyncio.fixture
async def store(monkeypatch):
    executable = shutil.which("redis-server")
    if not executable:
        pytest.skip("redis-server required for the local lock integration tests")
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "local.sock")
        process = subprocess.Popen(
            [executable, "--port", "0", "--unixsocket", path, "--save", "",
             "--appendonly", "no", "--dir", directory],
            stdout=subprocess.DEVNULL,
        )
        client = redis.Redis(unix_socket_path=path, decode_responses=True)
        try:
            for _ in range(100):
                if Path(path).exists() or process.poll() is not None:
                    break
                await asyncio.sleep(.01)
            await client.ping()

            async def get_client():
                return client

            monkeypatch.setattr(sessions, "get_async_redis", get_client)
            yield sessions.ImprovedSessionManager(redis_client=object()), client
        finally:
            await client.aclose()
            process.terminate()
            process.wait(timeout=5)


@pytest.mark.asyncio
async def test_expired_lock_cannot_replace_newer_state(store):
    manager, client = store
    stale = ConversationSession(session_id="test")
    async with manager.async_session_lock("test") as original:
        assert 0 < await client.ttl(original.name) <= 30
        await client.pexpire(original.name, 1)
        await asyncio.sleep(.02)
        async with manager.async_session_lock("test") as successor:
            fresh = ConversationSession(session_id="test", detected_language="es")
            await manager.asave_session_with_backup(fresh, lock=successor)
            with pytest.raises(sessions.SessionLockTimeout):
                await manager.asave_session_with_backup(stale, lock=original)
            assert await successor.owned()
    assert (await manager.aget_active_session("test")).detected_language == "es"


@pytest.mark.asyncio
async def test_same_session_serializes_and_other_session_proceeds(store):
    manager, _ = store
    entered, finish = asyncio.Event(), asyncio.Event()

    async def turn(sid, text):
        async with manager.async_session_lock(sid) as lock:
            session = await manager.aget_or_restore_session(sid)
            if text == "first":
                entered.set()
                await asyncio.wait_for(finish.wait(), 3)
            session.add_conversation_entry(text, "answer")
            await manager.asave_session_with_backup(session, lock=lock)

    first = asyncio.create_task(turn("A", "first"))
    await asyncio.wait_for(entered.wait(), 2)
    second = asyncio.create_task(turn("A", "second"))
    await asyncio.wait_for(turn("B", "other"), 2)
    assert not second.done()
    finish.set()
    await asyncio.gather(first, second)
    for sid, expected in (("A", ["first", "second"]), ("B", ["other"])):
        session = await manager.aget_active_session(sid)
        assert [x["query"] for x in session.conversation_history] == expected


@pytest.mark.asyncio
async def test_preference_restore_and_scoped_replay(store):
    manager, client = store
    request_id = uuid4()
    async with manager.async_session_lock("s") as lock:
        session = ConversationSession(session_id="s", user_preferences={"feelings": {"happy"}})
        await manager.asave_session_with_backup(
            session, lock=lock, request_id=request_id, fingerprint="query", response={"response": "ok"}
        )
    assert (await manager.aget_completed("s", request_id, "query"))["response"] == "ok"
    assert await manager.aget_completed("other", request_id, "query") is None
    with pytest.raises(sessions.RequestConflict):
        await manager.aget_completed("s", request_id, "different")
    await client.delete("session:s")
    restored = await manager.aget_or_restore_session("s")
    assert restored.is_restored and restored.user_preferences == session.user_preferences
