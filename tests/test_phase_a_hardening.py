"""Targeted hardening & coverage tests for the Phase A Pre-Merge Sprint."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from alembic import command
from alembic.config import Config
from fastapi import BackgroundTasks
from openai import RateLimitError
from pydantic import ValidationError
from qdrant_client import models
from sqlalchemy.orm import sessionmaker

from clinex_ai.api.v1 import deps
from clinex_ai.cache.redis_cache import InMemoryHashCache, NoOpHashCache, RedisHashCache
from clinex_ai.core.config import Settings, resolve_data_dir, resolve_project_root
from clinex_ai.db.base import Base
from clinex_ai.db.models import ClinicalEdge, ClinicalNode, Doctor, Specialty
from clinex_ai.db.session import (
    create_async_db_engine,
    create_db_engine,
    get_async_session_factory,
    init_db,
)
from clinex_ai.etl.migrate_to_phase_a import migrate_sql_data
from clinex_ai.main import create_app
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.providers.base import EmbeddingProviderError
from clinex_ai.providers.gapgpt import (
    GapGPTEmbeddingProvider,
    GapGPTLLMProvider,
    GapGPTRerankerProvider,
)
from clinex_ai.schemas.clinical import LLMClinicalSignals
from clinex_ai.schemas.doctor import DoctorFilterParams
from clinex_ai.schemas.safety import RedFlagAlert
from clinex_ai.schemas.search import DoctorSemanticSearchRequest
from clinex_ai.search.embedder import FastEmbedder
from clinex_ai.search.ranking import HybridWeights
from clinex_ai.search.service import HybridDoctorSearchService
from clinex_ai.search.vector_store import AsyncQdrantVectorStore, VectorHit
from clinex_ai.services.doctor_service import SQLAlchemyDoctorRepository
from clinex_ai.triage import NoOpSemanticTriageHook, evaluate_triage_level
from clinex_ai.triage.signal_extractor import extract_deterministic_signals


def _make_rate_limit_error() -> RateLimitError:
    req = httpx.Request("POST", "https://api.gapgpt.ir/v1/embeddings")
    resp: Any = httpx.Response(429, request=req, json={"error": {"message": "rate limit"}})
    return RateLimitError("Too many requests", response=resp, body=None)


class TestNegationAndTriageHardening(unittest.TestCase):
    """Non-regex hardening tests (P1-A09, P3-A16); regex redesign deferred to V2 ADR."""

    def test_negated_conditions_whitelist_excludes_non_clinical_nouns(self) -> None:
        sig = extract_deterministic_signals("بیمه ندارم ولی سردرد دارم و تب ندارم")
        self.assertNotIn("بیمه", sig.negated_conditions)
        self.assertIn("تب", sig.negated_conditions)

    def test_multi_drug_local_dose_duration_prevents_bleed(self) -> None:
        eng = MedicationAwarenessEngine(load_native_disk_sources=False)
        res = eng.scan("سرترالین 50 میلی‌گرم برای 3 ماه می‌خورم و ملاتونین هم مصرف می‌کنم")
        self.assertEqual(res.auto_modified_count, 0)
        by_name: dict[str, Any] = {}
        for m in res.mentions:
            assert m.canonical_generic is not None
            by_name[m.canonical_generic.lower()] = m
        self.assertIn("sertraline", by_name)
        self.assertIn("melatonin", by_name)
        self.assertEqual(by_name["sertraline"].dose_mentioned, "50 میلی‌گرم")
        self.assertEqual(by_name["sertraline"].duration_mentioned, "3 ماه")
        self.assertFalse(by_name["sertraline"].dose_needed)
        self.assertIsNone(by_name["melatonin"].dose_mentioned)
        self.assertIsNone(by_name["melatonin"].duration_mentioned)
        self.assertTrue(by_name["melatonin"].dose_needed)
        self.assertTrue(by_name["melatonin"].duration_needed)
        self.assertTrue(all(m.requires_confirmation for m in res.mentions))


class TestSchemaAndDataDirHardening(unittest.TestCase):
    """Verify P2-A13 RedFlagAlert 4-level validation, Alembic 0002, and P0-A04 CLINEX_DATA_DIR."""

    def test_red_flag_alert_four_level_validation(self) -> None:
        self.assertEqual(RedFlagAlert(triggered=False, severity="none").severity, "none")
        self.assertEqual(
            RedFlagAlert(triggered=False, severity="soft_screening").severity, "soft_screening"
        )
        self.assertEqual(RedFlagAlert(triggered=True, severity="urgent").severity, "urgent")
        self.assertEqual(RedFlagAlert(triggered=True, severity="emergency").severity, "emergency")
        with self.assertRaises(ValidationError):
            RedFlagAlert(triggered=True, severity="soft_screening")
        with self.assertRaises(ValidationError):
            RedFlagAlert(triggered=False, severity="urgent")

    def test_resolve_data_dir_honors_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            with patch.dict("os.environ", {"CLINEX_DATA_DIR": str(data_dir)}):
                self.assertEqual(resolve_data_dir(), data_dir.resolve())
                self.assertEqual(resolve_project_root(), Path(tmp).resolve())

    def test_alembic_env_detects_mssql_backend(self) -> None:
        import importlib.util

        env_path = Path(__file__).resolve().parents[1] / "alembic" / "env.py"
        text = env_path.read_text(encoding="utf-8")
        self.assertIn('if lowered.startswith("mssql"):', text)
        self.assertIsNotNone(importlib.util.find_spec("alembic"))

    def test_alembic_0001_0002_upgrade_and_downgrade_on_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mig.db"
            cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
            with patch.dict(
                "os.environ",
                {"ALEMBIC_DATABASE_URL": f"sqlite:///{db_path.as_posix()}"},
            ):
                command.upgrade(cfg, "head")
                conn = sqlite3.connect(db_path)
                try:
                    rev = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
                    self.assertEqual(rev, "0002_phase_a_triggers")
                finally:
                    conn.close()
                command.downgrade(cfg, "0001_phase_a_initial")
                command.downgrade(cfg, "base")

    def test_migrate_sql_data_idempotent_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.db"
            dst = Path(tmp) / "dst.db"
            src_engine = create_db_engine(f"sqlite:///{src.as_posix()}")
            dst_engine = create_db_engine(f"sqlite:///{dst.as_posix()}")
            init_db(src_engine)
            init_db(dst_engine)
            Session = sessionmaker(bind=src_engine)
            with Session() as db:
                sp = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
                db.add(sp)
                db.flush()
                doc = Doctor(
                    external_id="d-1",
                    full_name="دکتر الف",
                    specialty_id=sp.id,
                    bio="متخصص سردرد و میگرن",
                    rating=4.8,
                    review_count=12,
                    is_available=True,
                    is_online=True,
                    source_platform="snappdoctor",
                )
                n1 = ClinicalNode(
                    node_key="sym:headache",
                    node_type="symptom",
                    label_en="Headache",
                    label_fa="سردرد",
                    source_provenance="test",
                    license_tag="test",
                )
                n2 = ClinicalNode(
                    node_key="spec:neurology",
                    node_type="specialty",
                    label_en="Neurology",
                    label_fa="مغز و اعصاب",
                    source_provenance="test",
                    license_tag="test",
                )
                db.add_all([doc, n1, n2])
                db.flush()
                db.add(
                    ClinicalEdge(
                        source_node_id=n1.id,
                        target_node_id=n2.id,
                        relation_type="routes_to",
                        weight=0.9,
                        source_provenance="test",
                        license_tag="test",
                    )
                )
                db.commit()

            src_engine.dispose()
            dst_engine.dispose()

            counts1 = migrate_sql_data(src, f"sqlite:///{dst.as_posix()}")
            counts2 = migrate_sql_data(src, f"sqlite:///{dst.as_posix()}")
            self.assertEqual(counts1["specialties"], 1)
            self.assertEqual(counts1["doctors"], 1)
            self.assertEqual(counts1["clinical_nodes"], 2)
            self.assertEqual(counts1["clinical_edges"], 1)
            self.assertEqual(counts2, counts1)


class TestResilienceAsyncAndAdapters(unittest.IsolatedAsyncioTestCase):
    """Verify P1-A06, P1-A07, P2-A12, mocked remote Qdrant, and GapGPT adapters."""

    async def test_redis_circuit_breaker_opens_and_short_circuits(self) -> None:
        cache = RedisHashCache(
            "redis://127.0.0.1:6399/0",
            socket_timeout_seconds=0.1,
            circuit_breaker_seconds=30.0,
        )
        fake_client = MagicMock()
        fake_client.get = AsyncMock(side_effect=ConnectionError("redis down"))
        fake_client.set = AsyncMock(side_effect=ConnectionError("redis down"))
        fake_client.ping = AsyncMock(side_effect=ConnectionError("redis down"))
        fake_client.aclose = AsyncMock(return_value=None)
        cache._client = fake_client

        self.assertIsNone(await cache.aget_embedding("k1"))
        self.assertTrue(cache.circuit_open)
        self.assertIsNone(await cache.aget_embedding("k1"))
        self.assertIsNone(await cache.aget_signals("k2"))
        await cache.aset_embedding("k1", [0.1, 0.2], ttl_seconds=60)
        await cache.aset_signals("k2", {"a": 1}, ttl_seconds=60)
        self.assertFalse(await cache.ping())
        # Underlying client was hit only ONCE before breaker opened
        self.assertEqual(fake_client.get.await_count, 1)
        await cache.aclose()

    async def test_gapgpt_embedding_retries_rate_limit_429_and_reranker_arerank(self) -> None:
        emb = GapGPTEmbeddingProvider(
            api_key="sk-test-dummy",
            model_name="gemini-embedding-2",
            base_url="https://api.gapgpt.ir/v1",
            timeout_seconds=1.0,
            max_retries=1,
        )
        ok_resp = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0, 4.0])])
        with (
            patch.object(
                emb._client.embeddings,
                "create",
                side_effect=[_make_rate_limit_error(), ok_resp],
            ) as sync_create,
            patch.object(
                emb._async_client.embeddings,
                "create",
                new_callable=AsyncMock,
                side_effect=[_make_rate_limit_error(), ok_resp],
            ) as async_create,
        ):
            v_sync = emb.embed_query("میگرن")
            self.assertAlmostEqual(v_sync[0], 0.6, places=4)
            self.assertEqual(sync_create.call_count, 2)

            v_async = await emb.aembed_query("میگرن")
            self.assertAlmostEqual(v_async[1], 0.8, places=4)
            self.assertEqual(async_create.await_count, 2)
            self.assertEqual(emb.base_url, "https://api.gapgpt.ir/v1")

        # Async exhaust -> EmbeddingProviderError
        with patch.object(
            emb._async_client.embeddings,
            "create",
            new_callable=AsyncMock,
            side_effect=_make_rate_limit_error(),
        ):
            with self.assertRaises(EmbeddingProviderError):
                await emb.aembed_query("میگرن")

        # Reranker async path
        llm = GapGPTLLMProvider(
            api_key="sk-test-dummy",
            model_name="gpt-6-luna",
            base_url="https://api.gapgpt.ir/v1",
        )
        score_payload = json.dumps({"scores": [{"id": 2, "score": 0.9}, {"id": 1, "score": 0.4}]})
        with patch.object(
            llm._async_client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=score_payload))]
            ),
        ):
            reranker = GapGPTRerankerProvider(llm)
            ranked = await reranker.arerank("سردرد", [(1, "bio1"), (2, "bio2")], top_k=2)
        self.assertEqual(ranked, [(2, 0.9), (1, 0.4)])
        await emb.aclose()
        await llm.aclose()

    async def test_async_qdrant_remote_paths_and_alias_ttl_swap(self) -> None:
        store = AsyncQdrantVectorStore(
            collection_name="clinex_doctors_active",
            url="http://mock-qdrant:6333",
            alias_ttl_seconds=0.05,
            hybrid_cache_ttl_seconds=30.0,
        )
        fake_client = MagicMock()
        fake_client.get_aliases = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    aliases=[
                        SimpleNamespace(
                            alias_name="clinex_doctors_active",
                            collection_name="v2",
                        )
                    ]
                ),
                SimpleNamespace(
                    aliases=[
                        SimpleNamespace(
                            alias_name="clinex_doctors_active",
                            collection_name="v3",
                        )
                    ]
                ),
            ]
        )
        fake_client.collection_exists = AsyncMock(return_value=True)
        fake_client.get_collection = AsyncMock(
            return_value=SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors={"bio_dense": object(), "bridge_dense": object()}
                    )
                )
            )
        )
        fake_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id=10,
                        score=0.5,
                        payload={"specialty_slug": "neurology"},
                        vector={"bio_dense": [1.0, 0.0], "bridge_dense": [1.0, 0.0]},
                    )
                ]
            )
        )
        fake_client.count = AsyncMock(return_value=SimpleNamespace(count=291))
        fake_client.get_collections = AsyncMock(return_value=SimpleNamespace(collections=[]))
        fake_client.close = AsyncMock(return_value=None)
        store._async_client = fake_client

        # Alias TTL cache + swap
        self.assertEqual(await store.resolve_alias_target(), "v2")
        self.assertEqual(await store.resolve_alias_target(), "v2")
        self.assertEqual(fake_client.get_aliases.await_count, 1)
        await asyncio.sleep(0.06)
        self.assertEqual(await store.resolve_alias_target(), "v3")
        self.assertEqual(fake_client.get_aliases.await_count, 2)

        # is_hybrid_collection cache
        self.assertTrue(await store.is_hybrid_collection("v3"))
        self.assertTrue(await store.is_hybrid_collection("v3"))
        self.assertEqual(fake_client.get_collection.await_count, 1)

        # Hybrid + sparse + dense + count + health + close
        bm25 = models.SparseVector(indices=[1, 2], values=[0.5, 0.5])
        ph = models.SparseVector(indices=[3], values=[0.8])
        h_hits = await store.search_hybrid(
            query_vector=[1.0, 0.0], bm25_sparse=bm25, phonetic_sparse=ph, limit=5
        )
        self.assertEqual(h_hits[0].doctor_id, 10)
        s_hits = await store.search_sparse_only(bm25_sparse=bm25, phonetic_sparse=ph, limit=5)
        self.assertEqual(len(s_hits), 1)
        d_hits = await store.search([1.0, 0.0], limit=5, specialty_slug="neurology")
        self.assertEqual(len(d_hits), 1)
        self.assertEqual(await store.count(), 291)
        self.assertTrue(await store.health_check())
        await store.aclose()

    async def test_shared_gateway_outage_skips_llm_and_lowers_sparse_urgent_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "svc.db"
            engine = create_async_db_engine(f"sqlite:///{db_path.as_posix()}")
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            factory = get_async_session_factory(engine)
            async with factory() as db:
                sp = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
                db.add(sp)
                await db.flush()
                db.add_all(
                    [
                        Doctor(
                            id=1,
                            external_id="doc-off",
                            full_name="دکتر آفلاین",
                            specialty_id=sp.id,
                            bio="سردرد رعدآسا",
                            rating=4.9,
                            review_count=50,
                            is_available=True,
                            is_online=False,
                            source_platform="test",
                        ),
                        Doctor(
                            id=2,
                            external_id="doc-on",
                            full_name="دکتر آنلاین",
                            specialty_id=sp.id,
                            bio="سردرد رعدآسا",
                            rating=4.5,
                            review_count=10,
                            is_available=True,
                            is_online=True,
                            source_platform="test",
                        ),
                    ]
                )
                await db.commit()

            class _DeadEmbedder:
                model_name = "gemini-embedding-2"
                dimension = 2
                base_url = "https://api.gapgpt.ir/v1"

                def embed_passages(self, texts: list[str]) -> list[list[float]]:
                    return []

                def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
                    raise EmbeddingProviderError("down")

                async def aembed_query(
                    self,
                    text: str,
                    *,
                    already_cleaned: bool = False,
                ) -> list[float]:
                    raise EmbeddingProviderError("down")

            fake_llm = MagicMock()
            fake_llm.model_name = "gpt-6-luna"
            fake_llm.base_url = "https://api.gapgpt.ir/v1"
            fake_llm.acomplete_json = AsyncMock(return_value={})

            fake_store = MagicMock(spec=AsyncQdrantVectorStore)
            fake_store.collection_name = "clinex_doctors_active"
            fake_store.resolve_alias_target = AsyncMock(return_value="clinex_doctors_v3")
            fake_store.search_sparse_only = AsyncMock(
                return_value=[
                    VectorHit(doctor_id=1, score=0.45),
                    VectorHit(doctor_id=2, score=0.333),
                ]
            )

            svc = HybridDoctorSearchService(
                vector_store=fake_store,
                embedder=_DeadEmbedder(),  # type: ignore[arg-type]
                weights=HybridWeights(),
                online_llm=fake_llm,
                cache=InMemoryHashCache(),
                doctors_alias="clinex_doctors_active",
            )
            bg = BackgroundTasks()
            async with factory() as db:
                resp = await svc.asearch(
                    db,
                    DoctorSemanticSearchRequest(query="بدترین سردرد عمرم ناگهان شروع شده"),
                    background_tasks=bg,
                    telemetry_session_factory=factory,
                )
            # 1. Alias refreshed dynamically (P1-A06)
            self.assertEqual(svc.alias_target, "clinex_doctors_v3")
            # 2. Shared dead gateway skipped LLM (P1-A07)
            self.assertEqual(fake_llm.acomplete_json.await_count, 0)
            self.assertTrue(resp.degraded_mode)
            self.assertTrue(resp.fail_open_triggered)
            self.assertEqual(resp.emergency_level, 3)
            # 3. Degraded sparse urgent floor 0.30 allows online doc (0.333) to flip ahead!
            self.assertEqual(resp.items[0].doctor.id, 2)
            # 4. Telemetry deferred to BackgroundTasks
            self.assertEqual(len(bg.tasks), 1)
            await bg()
            await engine.dispose()

    async def test_main_lifespan_warmup_and_graceful_shutdown(self) -> None:
        settings = Settings(app_env="development", db_backend="sqlite", database_url="sqlite:///:memory:")
        fake_store = MagicMock(spec=AsyncQdrantVectorStore)
        fake_store.health_check = AsyncMock(return_value=True)
        fake_store.resolve_alias_target = AsyncMock(return_value="clinex_doctors_v2")
        fake_store.aclose = AsyncMock(return_value=None)
        fake_cache = MagicMock()
        fake_cache.ping = AsyncMock(return_value=True)
        fake_cache.aclose = AsyncMock(return_value=None)
        fake_svc = MagicMock()
        fake_svc._embedder = SimpleNamespace(aclose=AsyncMock(return_value=None))
        fake_svc._online_llm = SimpleNamespace(aclose=AsyncMock(return_value=None))

        app = create_app(settings)
        with patch(
            "clinex_ai.main._build_search_service",
            return_value=(fake_svc, fake_store, fake_cache),
        ):
            async with app.router.lifespan_context(app):
                fake_store.health_check.assert_awaited_once()
                fake_cache.ping.assert_awaited_once()
                fake_svc.set_alias_target.assert_called_once_with("clinex_doctors_v2")
        fake_cache.aclose.assert_awaited_once()
        fake_store.aclose.assert_awaited_once()
        fake_svc._embedder.aclose.assert_awaited_once()
        fake_svc._online_llm.aclose.assert_awaited_once()

    def test_sync_sqlalchemy_doctor_repository_filters_and_lookup(self) -> None:
        engine = create_db_engine("sqlite:///:memory:")
        init_db(engine)
        Session = sessionmaker(bind=engine)
        with Session() as db:
            sp_n = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
            sp_p = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
            db.add_all([sp_n, sp_p])
            db.flush()
            d1 = Doctor(
                external_id="r-1",
                full_name="دکتر میگرن",
                specialty_id=sp_n.id,
                bio="درمان سردرد و میگرن مزمن",
                rating=4.9,
                review_count=40,
                is_available=True,
                is_online=True,
                source_platform="test",
            )
            d2 = Doctor(
                external_id="r-2",
                full_name="دکتر اضطراب",
                specialty_id=sp_p.id,
                bio="درمان اضطراب و بی‌خوابی",
                rating=4.2,
                review_count=10,
                is_available=False,
                is_online=False,
                source_platform="test",
            )
            db.add_all([d1, d2])
            db.commit()

            repo = SQLAlchemyDoctorRepository(db)
            self.assertEqual(len(repo.list_specialties()), 2)
            items, total = repo.list_doctors(
                DoctorFilterParams(
                    specialty_slug="neurology",
                    min_rating=4.5,
                    available_only=True,
                    online_only=True,
                    q="میگرن",
                    sort_by="rating",
                    sort_order="desc",
                )
            )
            self.assertEqual(total, 1)
            self.assertEqual(items[0].external_id, "r-1")
            _, total_asc = repo.list_doctors(
                DoctorFilterParams(sort_by="review_count", sort_order="asc")
            )
            self.assertEqual(total_asc, 2)
            found = repo.get_doctor_by_id(d1.id)
            self.assertIsNotNone(found)
            self.assertIsNone(repo.get_doctor_by_id(999999))
        engine.dispose()

    async def test_deps_builders_and_aget_hybrid_search_service(self) -> None:
        noop = deps._build_cache(Settings(app_env="test", redis_url=None))
        self.assertIsInstance(noop, NoOpHashCache)
        rcache = deps._build_cache(Settings(app_env="test", redis_url="redis://127.0.0.1:6399/0"))
        self.assertIsInstance(rcache, RedisHashCache)
        await rcache.aclose()

        emb_g, llm_g = deps._build_embedder_and_llm(
            Settings(app_env="test", llm_provider="gapgpt", gapgpt_api_key="sk-test-dummy")
        )
        assert isinstance(emb_g, GapGPTEmbeddingProvider)
        assert isinstance(llm_g, GapGPTLLMProvider)
        await emb_g.aclose()
        await llm_g.aclose()

        emb_local, llm_local = deps._build_embedder_and_llm(
            Settings(app_env="test", llm_provider="ollama", gapgpt_api_key=None)
        )
        self.assertIsInstance(emb_local, FastEmbedder)
        self.assertIsNone(llm_local)

        app = create_app(Settings(app_env="test"))
        fake_req = SimpleNamespace(app=app)
        self.assertEqual(deps.get_active_settings(fake_req).app_env, "test")  # type: ignore[arg-type]

        fake_svc = MagicMock(spec=HybridDoctorSearchService)
        fake_store = MagicMock(spec=AsyncQdrantVectorStore)
        with patch.object(
            deps,
            "_build_search_service",
            return_value=(fake_svc, fake_store, NoOpHashCache()),
        ):
            resolved = await deps.aget_hybrid_search_service(fake_req)  # type: ignore[arg-type]
            resolved_again = await deps.aget_hybrid_search_service(fake_req)  # type: ignore[arg-type]
        self.assertIs(resolved, fake_svc)
        self.assertIs(resolved_again, fake_svc)


class TestMinimalEmergencyBaselineSeam(unittest.TestCase):
    """Offline tests for minimal_baseline_v1 triage mode and FutureSemanticTriageHook seam."""

    def test_default_minimal_baseline_mode_and_non_blocking_levels(self) -> None:
        cases = [
            (0, LLMClinicalSignals(complaint_domain="neurology")),
            (
                1,
                LLMClinicalSignals(
                    complaint_domain="psychiatry",
                    psych_risk_signals=["severe_depression_hopelessness"],
                ),
            ),
            (
                2,
                LLMClinicalSignals(
                    complaint_domain="psychiatry",
                    psych_risk_signals=["acute_panic_or_crisis"],
                ),
            ),
            (
                3,
                LLMClinicalSignals(
                    complaint_domain="neurology",
                    neuro_red_flags=["hemiparesis"],
                ),
            ),
        ]
        for expected_level, signals in cases:
            decision = evaluate_triage_level(signals)
            self.assertEqual(decision.emergency_level, expected_level)
            self.assertEqual(decision.triage_engine_mode, "minimal_baseline_v1")
            self.assertIs(decision.needs_future_semantic_review, False)
            if expected_level == 3:
                self.assertIsNotNone(decision.emergency_alert)
                assert decision.emergency_alert is not None
                self.assertIs(decision.emergency_alert.blocks_user_flow, False)

    def test_noop_semantic_hook_keeps_flag_false(self) -> None:
        hook = NoOpSemanticTriageHook()
        l0_signals = LLMClinicalSignals(complaint_domain="psychology")
        l3_signals = LLMClinicalSignals(
            complaint_domain="neurology",
            onset_speed="sudden_thunderclap",
            neuro_red_flags=["thunderclap_headache"],
        )
        d0 = evaluate_triage_level(l0_signals, semantic_hook=hook)
        d3 = evaluate_triage_level(l3_signals, semantic_hook=hook)
        self.assertEqual(d0.emergency_level, 0)
        self.assertEqual(d3.emergency_level, 3)
        self.assertEqual(d0.triage_engine_mode, "minimal_baseline_v1")
        self.assertEqual(d3.triage_engine_mode, "minimal_baseline_v1")
        self.assertIs(d0.needs_future_semantic_review, False)
        self.assertIs(d3.needs_future_semantic_review, False)

    def test_custom_future_semantic_hook_flags_without_changing_decision(self) -> None:
        class _AlwaysFlagHook:
            def should_flag_for_semantic_review(self, signals: LLMClinicalSignals) -> bool:
                _ = signals
                return True

        hook = _AlwaysFlagHook()
        l0_signals = LLMClinicalSignals(complaint_domain="neurology")
        l3_signals = LLMClinicalSignals(
            complaint_domain="psychiatry",
            psych_risk_signals=["active_self_harm_or_overdose"],
        )
        d0 = evaluate_triage_level(l0_signals, semantic_hook=hook)
        d3 = evaluate_triage_level(l3_signals, semantic_hook=hook)
        self.assertEqual(d0.emergency_level, 0)
        self.assertIs(d0.online_priority_flipped, False)
        self.assertIs(d0.needs_future_semantic_review, True)
        self.assertEqual(d0.triage_engine_mode, "minimal_baseline_v1")
        self.assertEqual(d3.emergency_level, 3)
        self.assertIs(d3.online_priority_flipped, True)
        self.assertIs(d3.needs_future_semantic_review, True)
        self.assertEqual(d3.triage_engine_mode, "minimal_baseline_v1")
        self.assertIsNotNone(d3.emergency_alert)
        assert d3.emergency_alert is not None
        self.assertIs(d3.emergency_alert.blocks_user_flow, False)


if __name__ == "__main__":
    unittest.main()
