"""Lifecycle of the compiled graph: Postgres checkpointer + dependencies.

The graph is built lazily on first use, so the service starts (and the rest of
the endpoints work) even when the checkpointer tables are not reachable yet.
`close()` is called on shutdown to release the connection pool.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import logfire
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import settings
from app.db import AsyncSessionLocal
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.graph.build import build_graph
from app.graph.nodes import GraphDependencies
from app.services.openai_client import get_openai_client


def checkpointer_dsn() -> str:
    """The SQLAlchemy URL of the project database in the form psycopg expects."""
    return settings.database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


class GraphRuntime:
    """Owns the Postgres connection pool and the checkpointer, which every graph
    of the service shares, and builds the graph of the sequential flow."""

    def __init__(self) -> None:
        self._graph: CompiledStateGraph | None = None
        self._pool: AsyncConnectionPool | None = None
        self._saver: AsyncPostgresSaver | None = None
        self._deps: GraphDependencies | None = None
        self._lock = asyncio.Lock()

    async def _ensure_ready(self) -> None:
        if self._saver is not None:
            return
        client = get_openai_client()
        if client is None:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        pool = AsyncConnectionPool(
            conninfo=checkpointer_dsn(),
            max_size=5,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=False,
        )
        await pool.open()
        saver = AsyncPostgresSaver(pool)
        # Creates the checkpoint tables on first run; a no-op afterwards.
        await saver.setup()
        self._deps = GraphDependencies(
            client=client,
            session_factory=AsyncSessionLocal,
            embed_one=OpenAIEmbedder().embed_one,
            model=settings.graph_model,
            effort=settings.graph_reasoning_effort,
            matches_per_component=settings.graph_matches_per_component,
        )
        self._pool = pool
        self._saver = saver

    async def shared(self) -> tuple[AsyncPostgresSaver, GraphDependencies]:
        """The checkpointer and the dependencies, created on first use."""
        async with self._lock:
            await self._ensure_ready()
        assert self._saver is not None and self._deps is not None
        return self._saver, self._deps

    async def graph(self) -> CompiledStateGraph:
        if self._graph is None:
            saver, deps = await self.shared()
            self._graph = build_graph(saver, deps)
        return self._graph

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        self._pool = None
        self._saver = None
        self._deps = None
        self._graph = None


runtime = GraphRuntime()


async def get_graph_runtime() -> GraphRuntime:
    """FastAPI dependency (overridable in tests)."""
    return runtime


async def run_estimation(graph: CompiledStateGraph, transcript: str) -> tuple[str, dict[str, Any]]:
    """Run the graph once. The estimation id doubles as the checkpoint thread id,
    so every execution has its own persisted history."""
    estimation_id = str(uuid4())
    config = {"configurable": {"thread_id": estimation_id}}
    with logfire.span("estimation run {estimation_id}", estimation_id=estimation_id):
        result = await graph.ainvoke({"transcript": transcript}, config)
    return estimation_id, result


@asynccontextmanager
async def lifespan(app):  # noqa: ANN001 - FastAPI app, only needed for the signature
    yield
    await runtime.close()
