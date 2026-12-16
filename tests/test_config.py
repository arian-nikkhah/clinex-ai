"""Unit tests for Pydantic v2 environment configuration loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from clinex_ai.core.config import Settings


class TestSettings(unittest.TestCase):
    def test_defaults_load_cleanly(self) -> None:
        settings = Settings()
        self.assertEqual(settings.app_name, "Clinex AI")
        self.assertEqual(settings.api_v1_prefix, "/api/v1")
        self.assertEqual(settings.db_backend, "postgresql")
        self.assertIsNone(settings.qdrant_api_key)

    def test_from_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "APP_ENV=test\nAPI_V1_PREFIX=/api/v1/\nQDRANT_API_KEY=\n",
                encoding="utf-8",
            )
            settings = Settings.from_env(dotenv_path=env_path)
            self.assertEqual(settings.app_env, "test")
            self.assertEqual(settings.api_v1_prefix, "/api/v1")
            self.assertIsNone(settings.qdrant_api_key)

    def test_invalid_api_prefix_raises(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(api_v1_prefix="api/v1")


if __name__ == "__main__":
    unittest.main()
