"""HTTP and unit tests for FastAPI app factory and health endpoint."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from clinex_ai.core.config import Settings
from clinex_ai.main import create_app


class TestHealthEndpoint(unittest.TestCase):
    def test_app_registers_health_route(self) -> None:
        app = create_app()
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/v1/health", paths)

    def test_http_health_returns_ok_with_default_settings(self) -> None:
        app = create_app(Settings())
        with TestClient(app) as client:
            response = client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "Clinex AI",
                "version": "0.1.0",
                "environment": "development",
            },
        )

    def test_http_health_respects_injected_settings(self) -> None:
        custom = Settings(
            app_name="Clinex Staging",
            app_env="staging",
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
                "environment": "staging",
            },
        )


if __name__ == "__main__":
    unittest.main()
