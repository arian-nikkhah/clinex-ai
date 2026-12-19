"""FastAPI application factory for Clinex AI."""

from __future__ import annotations

from fastapi import FastAPI

from clinex_ai.api.v1.router import api_router
from clinex_ai.core.config import Settings, get_settings
from clinex_ai.core.logging import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        debug=active_settings.app_debug,
        description=(
            "Neuro-Psych Triage, Doctor Matching, and Pre-Visit Intake Copilot "
            "(Backend Microservice)."
        ),
    )
    application.state.settings = active_settings
    application.include_router(api_router, prefix=active_settings.api_v1_prefix)
    return application


app = create_app()
