"""HTTP integration tests for Phase 1 Step 4 FastAPI endpoints."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import AsyncGenerator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from clinex_ai.core.config import Settings
from clinex_ai.db import (
    Doctor,
    Specialty,
    create_async_db_engine,
    create_db_engine,
    get_async_db,
    get_async_db_for_factory,
    get_async_session_factory,
    get_session_factory,
    init_db,
)
from clinex_ai.main import create_app


class TestPhase1ApiEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_url = f"sqlite:///{(Path(self.tmpdir.name) / 'api_v1.db').as_posix()}"
        self.engine = create_db_engine(self.db_url, echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)
        self.async_engine = create_async_db_engine(self.db_url, echo=False)
        self.AsyncSessionLocal = get_async_session_factory(self.async_engine)

        with self.SessionLocal() as db:
            neuro = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
            psych = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
            psycho = Specialty(slug="psychology", name_fa="روانشناسی", name_en="Psychology")
            db.add_all([neuro, psych, psycho])
            db.flush()

            db.add_all(
                [
                    Doctor(
                        external_id="n-1",
                        source_platform="snappdoctor",
                        full_name="دکتر الف",
                        specialty_id=neuro.id,
                        bio=(
                            "متخصص مغز و اعصاب با تمرکز بر میگرن، ام\u200cاس و "
                            "سکته\u200cهای مغزی (EMG_NCS)."
                        ),
                        rating=4.9,
                        review_count=150,
                        is_available=True,
                        profile_url="https://snapp.doctor/n-1",
                    ),
                    Doctor(
                        external_id="n-2",
                        source_platform="snappdoctor",
                        full_name="دکتر ب",
                        specialty_id=neuro.id,
                        bio="متخصص مغز و اعصاب، درمان سرگیجه و صرع.",
                        rating=4.9,
                        review_count=40,
                        is_available=False,
                    ),
                    Doctor(
                        external_id="p-1",
                        source_platform="snappdoctor",
                        full_name="دکتر ج",
                        specialty_id=psych.id,
                        bio="متخصص روانپزشکی، درمان بیش\u200cفعالی و روان\u200cدرمانی اضطراب.",
                        rating=4.6,
                        review_count=90,
                        is_available=True,
                    ),
                ]
            )
            db.commit()

        self.app = create_app(
            Settings(app_env="test", db_backend="sqlite", database_url=self.db_url)
        )

        async def _override_async_db() -> AsyncGenerator[AsyncSession, None]:
            async for session in get_async_db_for_factory(self.AsyncSessionLocal):
                yield session

        self.app.dependency_overrides[get_async_db] = _override_async_db
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self.engine.dispose()
        import asyncio

        asyncio.run(self.async_engine.dispose())
        self.tmpdir.cleanup()

    def test_openapi_registers_all_phase1_routes(self) -> None:
        paths = set(self.app.openapi()["paths"].keys())
        self.assertIn("/api/v1/health", paths)
        self.assertIn("/api/v1/specialties", paths)
        self.assertIn("/api/v1/doctors", paths)
        self.assertIn("/api/v1/doctors/{doctor_id}", paths)

    def test_create_app_uses_injected_settings_database_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_url = f"sqlite:///{(Path(tmpdir) / 'isolated.db').as_posix()}"
            eng = create_db_engine(db_url, echo=False)
            init_db(eng)
            with get_session_factory(eng)() as db:
                db.add(Specialty(slug="sleep-medicine", name_fa="طب خواب", name_en="Sleep"))
                db.commit()
            eng.dispose()

            isolated_app = create_app(
                Settings(app_env="test", db_backend="sqlite", database_url=db_url)
            )
            with TestClient(isolated_app) as isolated_client:
                resp = isolated_client.get("/api/v1/specialties")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual([s["slug"] for s in resp.json()], ["sleep-medicine"])

    def test_list_specialties_reads_dynamically_from_db(self) -> None:
        resp = self.client.get("/api/v1/specialties")
        self.assertEqual(resp.status_code, 200)
        slugs = [item["slug"] for item in resp.json()]
        self.assertEqual(slugs, ["neurology", "psychiatry", "psychology"])

        with self.SessionLocal() as db:
            db.add(Specialty(slug="endocrinology", name_fa="غدد", name_en="Endocrinology"))
            db.commit()

        resp2 = self.client.get("/api/v1/specialties")
        self.assertEqual(resp2.status_code, 200)
        slugs2 = [item["slug"] for item in resp2.json()]
        self.assertIn("endocrinology", slugs2)

    def test_list_doctors_filtering_sorting_search_zwnj_and_wildcards(self) -> None:
        resp = self.client.get("/api/v1/doctors")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["total"], 3)
        self.assertEqual([d["full_name"] for d in data["items"]], ["دکتر الف", "دکتر ب", "دکتر ج"])
        self.assertEqual(data["items"][0]["external_id"], "n-1")
        self.assertEqual(data["items"][0]["source_platform"], "snappdoctor")

        # Sort by review_count ASC
        resp_asc = self.client.get(
            "/api/v1/doctors", params={"sort_by": "review_count", "sort_order": "asc"}
        )
        self.assertEqual(resp_asc.status_code, 200)
        self.assertEqual(
            [d["full_name"] for d in resp_asc.json()["items"]],
            ["دکتر ب", "دکتر ج", "دکتر الف"],
        )

        # Filter by specialty_slug + available_only
        resp_neuro = self.client.get(
            "/api/v1/doctors",
            params={"specialty_slug": "NEUROLOGY", "available_only": "true"},
        )
        self.assertEqual(resp_neuro.status_code, 200)
        neuro_data = resp_neuro.json()
        self.assertEqual(neuro_data["total"], 1)
        self.assertEqual(neuro_data["items"][0]["full_name"], "دکتر الف")
        self.assertEqual(neuro_data["items"][0]["specialty_name_fa"], "مغز و اعصاب")

        # Filter by min_rating + pagination
        resp_paged = self.client.get(
            "/api/v1/doctors",
            params={"min_rating": 4.8, "limit": 1, "offset": 1},
        )
        self.assertEqual(resp_paged.status_code, 200)
        paged = resp_paged.json()
        self.assertEqual(paged["total"], 2)
        self.assertEqual(len(paged["items"]), 1)
        self.assertEqual(paged["items"][0]["full_name"], "دکتر ب")

        # ZWNJ-flexible searches (with ZWNJ, space, or glued)
        for query in ("بیش\u200cفعالی", "بیش فعالی", "بیشفعالی", "روان\u200cدرمانی", "روان درمانی"):
            r_z = self.client.get("/api/v1/doctors", params={"q": query})
            self.assertEqual(r_z.status_code, 200)
            self.assertEqual(r_z.json()["total"], 1, f"Failed for query={query!r}")

        for query in ("ام\u200cاس", "ام اس", "سکته\u200cهای مغزی", "سکته های مغزی"):
            r_z = self.client.get("/api/v1/doctors", params={"q": query})
            self.assertEqual(r_z.status_code, 200)
            self.assertEqual(r_z.json()["total"], 1, f"Failed for query={query!r}")

        # SQL LIKE wildcard escaping
        self.assertEqual(self.client.get("/api/v1/doctors", params={"q": "%"}).json()["total"], 0)
        self.assertEqual(self.client.get("/api/v1/doctors", params={"q": "_"}).json()["total"], 1)

        # Invalid specialty_slug returns 422 with query location prefix
        resp_bad = self.client.get("/api/v1/doctors", params={"specialty_slug": "bad slug!"})
        self.assertEqual(resp_bad.status_code, 422)
        self.assertEqual(resp_bad.json()["detail"][0]["loc"][0], "query")

    def test_get_doctor_profile_and_not_found(self) -> None:
        resp_all = self.client.get("/api/v1/doctors")
        first_id = resp_all.json()["items"][0]["id"]

        resp_one = self.client.get(f"/api/v1/doctors/{first_id}")
        self.assertEqual(resp_one.status_code, 200)
        self.assertEqual(resp_one.json()["id"], first_id)
        self.assertEqual(resp_one.json()["specialty_slug"], "neurology")

        resp_missing = self.client.get("/api/v1/doctors/99999")
        self.assertEqual(resp_missing.status_code, 404)

        resp_invalid = self.client.get("/api/v1/doctors/0")
        self.assertEqual(resp_invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()
