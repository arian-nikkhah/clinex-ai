"""HTTP and unit tests for FastAPI app factory, health, and readiness endpoints."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from clinex_ai.cache.redis_cache import NoOpHashCache
from clinex_ai.core.config import Settings
from clinex_ai.main import create_app
from clinex_ai.search.vector_store import AsyncQdrantVectorStore


class TestHealthEndpoint(unittest.TestCase):
    def test_app_registers_health_and_readiness_routes(self) -> None:
        app = create_app(Settings(app_env="test"))
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/v1/health", paths)
        self.assertIn("/api/v1/health/ready", paths)

    def test_http_health_returns_ok_with_test_settings(self) -> None:
        app = create_app(Settings(app_env="test"))
        with TestClient(app) as client:
            response = client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "Clinex AI",
                "version": "0.1.0",
                "environment": "test",
            },
        )

    def test_http_health_respects_injected_settings(self) -> None:
        custom = Settings(
            app_name="Clinex Staging",
            app_env="test",
            app_version="0.2.0",
            api_v1_prefix="/api/v2",
        )
        app = create_app(custom)
        with TestClient(app) as client:
            response = client.get("/api/v2/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "Clinex Staging",
                "version": "0.2.0",
                "environment": "test",
            },
        )

    def test_readiness_returns_503_when_db_or_qdrant_unhealthy_in_prod_like_env(self) -> None:
        app = create_app(Settings(app_env="staging"))
        # Skip network warmup by injecting a failing mock vector store and no DB factory
        bad_qdrant = MagicMock(spec=AsyncQdrantVectorStore)
        bad_qdrant.health_check = AsyncMock(return_value=False)
        app.state.vector_store = bad_qdrant
        app.state.async_session_factory = None
        app.state.cache = NoOpHashCache()
        # Call without triggering lifespan warmup against real Docker
        client = TestClient(app)
        response = client.get("/api/v1/health/ready")
        self.assertEqual(response.status_code, 503)
        data = response.json()
        self.assertEqual(data["status"], "not_ready")
        self.assertEqual(data["checks"]["database"], "error")
        self.assertEqual(data["checks"]["qdrant"], "error")

    def test_readiness_returns_degraded_200_when_only_redis_down(self) -> None:
        app = create_app(Settings(app_env="test"))

        class _FakeSessionCtx:
            async def __aenter__(self) -> object:
                sess = MagicMock()
                sess.execute = AsyncMock(return_value=None)
                return sess

            async def __aexit__(self, *args: object) -> None:
                return None

        good_qdrant = MagicMock(spec=AsyncQdrantVectorStore)
        good_qdrant.health_check = AsyncMock(return_value=True)
        good_qdrant.aclose = AsyncMock(return_value=None)

        bad_cache = MagicMock()
        bad_cache.ping = AsyncMock(return_value=False)
        bad_cache.aclose = AsyncMock(return_value=None)

        app.state.async_session_factory = lambda: _FakeSessionCtx()
        app.state.vector_store = good_qdrant
        app.state.cache = bad_cache

        with TestClient(app) as client:
            response = client.get("/api/v1/health/ready")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "degraded")
        self.assertEqual(data["checks"]["database"], "ok")
        self.assertEqual(data["checks"]["qdrant"], "ok")
        self.assertEqual(data["checks"]["redis"], "error")


if __name__ == "__main__":
    unittest.main()
