"""Central v1 API router aggregating all modular sub-routers."""

from __future__ import annotations

from fastapi import APIRouter

from clinex_ai.api.v1.doctors import router as doctors_router
from clinex_ai.api.v1.health import router as health_router
from clinex_ai.api.v1.specialties import router as specialties_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(specialties_router)
api_router.include_router(doctors_router)
