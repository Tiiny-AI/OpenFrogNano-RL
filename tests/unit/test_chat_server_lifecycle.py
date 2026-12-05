"""Failure paths of the real HTTP listener, without model calls."""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
import httpx
import pytest

import molt.agents._chat_server as cs


def test_startup_error_before_readiness_is_propagated(monkeypatch):
    def fail(config):
        raise RuntimeError('bad server configuration')

    monkeypatch.setattr(cs.uvicorn.Config, 'load', fail)

    async def exercise():
        with pytest.raises(RuntimeError, match='bad server configuration'):
            await asyncio.wait_for(cs.serve_on_current_loop(FastAPI()), timeout=5)

    asyncio.run(exercise())


def test_shutdown_cancels_orphan_request_and_closes_idle_connection(monkeypatch):
    original = cs._AutoPortServer.__init__

    def configure(server, config):
        config.timeout_graceful_shutdown = 0
        original(server, config)

    monkeypatch.setattr(cs._AutoPortServer, '__init__', configure)

    async def exercise():
        entered, request_exited, lifespan_exited = asyncio.Event(), asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def lifespan(app):
            yield
            lifespan_exited.set()

        app = FastAPI(lifespan=lifespan)

        @app.get('/blocked')
        async def blocked():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                request_exited.set()

        port, task = await cs.serve_on_current_loop(app)
        async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
            request = asyncio.create_task(client.get(f'http://127.0.0.1:{port}/blocked'))
            await asyncio.wait_for(entered.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.gather(request, return_exceptions=True)
        assert request_exited.is_set()
        assert lifespan_exited.is_set()
        with pytest.raises(OSError):
            reader, writer = await asyncio.open_connection('127.0.0.1', port)
            writer.close()
            await writer.wait_closed()

    asyncio.run(exercise())
