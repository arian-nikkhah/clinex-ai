"""Unit tests for FastAPI app factory and health endpoint."""

from __future__ import annotations

import unittest

from clinex_ai.api.v1.health import health_check
from clinex_ai.main import create_app


class TestHealthEndpoint(unittest.TestCase):
    def test_app_registers_health_route(self) -> None:
        app = create_app()
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/v1/health", paths)

    def test_health_handler_returns_ok(self) -> None:
        response = health_check()
        self.assertEqual(response.status, "ok")
        self.assertEqual(response.service, "Clinex AI")


if __name__ == "__main__":
    unittest.main()
