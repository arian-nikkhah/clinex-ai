"""Unit tests for Pydantic v2 environment configuration loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from clinex_ai.core.config import Settings


class TestSettings(unittest.TestCase):
    def test_defaults_load_cleanly(self) -> None:
        settings = Settings()
        self.assertEqual(settings.app_name, "Clinex AI")
        self.assertEqual(settings.api_v1_prefix, "/api/v1")
        self.assertEqual(settings.db_backend, "postgresql")
        self.assertIsNone(settings.qdrant_api_key)

    def test_from_dotenv_file_isolated_from_host_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                (
                    'APP_NAME = "Clinex AI" # inline comment\n'
                    "APP_ENV=test # inline comment\n"
                    'export API_V1_PREFIX = "/api/v1/" # trailing slash & comment\n'
                    "QDRANT_API_KEY=\n"
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings.from_env(dotenv_path=env_path)
            self.assertEqual(settings.app_name, "Clinex AI")
            self.assertEqual(settings.app_env, "test")
            self.assertEqual(settings.api_v1_prefix, "/api/v1")
            self.assertIsNone(settings.qdrant_api_key)

    def test_production_debug_defaults_false_and_rejects_explicit_true(self) -> None:
        prod_settings = Settings(app_env="production")
        self.assertFalse(prod_settings.app_debug)

        with self.assertRaises(ValidationError):
            Settings(app_env="production", app_debug=True)

    def test_invalid_api_prefix_and_backend_mismatch_raise(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(api_v1_prefix="api/v1")

        with self.assertRaises(ValidationError):
            Settings(api_v1_prefix="/")

        with self.assertRaises(ValidationError):
            Settings(
                db_backend="mssql",
                database_url="postgresql+psycopg://clinex:pw@localhost:5432/clinex_ai",
            )

        with self.assertRaises(ValidationError):
            Settings(
                hybrid_weight_semantic=0.8,
                hybrid_weight_rating=0.3,
                hybrid_weight_availability=0.1,
            )


if __name__ == "__main__":
    unittest.main()
