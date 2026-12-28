"""Doctor search, structured filtering, and full profile endpoints (Phase 1, Step 4)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query, Request, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from clinex_ai.api.v1.deps import aget_hybrid_search_service, get_async_doctor_repository
from clinex_ai.db.session import get_async_db
from clinex_ai.schemas.common import PaginatedResponse
from clinex_ai.schemas.doctor import DoctorFilterParams, DoctorPublic
from clinex_ai.schemas.search import (
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
)
from clinex_ai.search.service import HybridDoctorSearchService, SpecialtyNotFoundError
from clinex_ai.services.doctor_service import AsyncDoctorRepositoryProtocol

router = APIRouter(prefix="/doctors", tags=["doctors"])

_HTTP_422: int = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


def parse_doctor_filters(
    specialty_slug: Annotated[
        str | None,
        Query(
            max_length=64,
            description="Dynamic specialty slug (e.g. neurology, psychiatry, psychology).",
        ),
    ] = None,
    min_rating: Annotated[
        float | None,
        Query(ge=0.0, le=5.0, description="Minimum doctor rating (0.0 to 5.0)."),
    ] = None,
    available_only: Annotated[
        bool,
        Query(description="When true, return only currently available doctors."),
    ] = False,
    online_only: Annotated[
        bool,
        Query(description="When true, return only instant-consult online doctors."),
    ] = False,
    q: Annotated[
        str | None,
        Query(max_length=200, description="Optional keyword search across doctor name and bio."),
    ] = None,
    sort_by: Annotated[
        Literal["rating", "review_count", "id"],
        Query(description="Primary sort field."),
    ] = "rating",
    sort_order: Annotated[
        Literal["asc", "desc"],
        Query(description="Sort direction."),
    ] = "desc",
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum items per page."),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0, description="Pagination offset."),
    ] = 0,
) -> DoctorFilterParams:
    """Validate and normalize query parameters into `DoctorFilterParams`."""
    try:
        return DoctorFilterParams(
            specialty_slug=specialty_slug,
            min_rating=min_rating,
            available_only=available_only,
            online_only=online_only,
            q=q,
            sort_by=sort_by,
            sort_order=sort_order,
            limit=limit,
            offset=offset,
        )
    except ValidationError as exc:
        errors = [
            {**err, "loc": ("query", *err["loc"])}
            for err in exc.errors(include_context=False)
        ]
        raise HTTPException(status_code=_HTTP_422, detail=errors) from exc


@router.get(
    "",
    response_model=PaginatedResponse[DoctorPublic],
    summary="Search and filter doctors by specialty, rating, availability, and keyword",
)
async def list_doctors(
    filters: Annotated[DoctorFilterParams, Depends(parse_doctor_filters)],
    repo: Annotated[AsyncDoctorRepositoryProtocol, Depends(get_async_doctor_repository)],
) -> PaginatedResponse[DoctorPublic]:
    """Return a paginated, sorted list of doctors matching the given filters."""
    items, total = await repo.list_doctors(filters)
    return PaginatedResponse[DoctorPublic](
        total=total,
        limit=filters.limit,
        offset=filters.offset,
        items=items,
    )


@router.post(
    "/search",
    response_model=DoctorSemanticSearchResponse,
    summary="Semantic & hybrid ranked doctor matching from layperson symptoms",
)
async def search_doctors_semantic(
    payload: DoctorSemanticSearchRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_async_db)],
    search_service: Annotated[HybridDoctorSearchService, Depends(aget_hybrid_search_service)],
) -> DoctorSemanticSearchResponse:
    """Match a layperson symptom description semantically and rank with live SQL signals."""
    try:
        telemetry_factory = getattr(request.app.state, "async_session_factory", None)
        return await search_service.asearch(
            db,
            payload,
            background_tasks=background_tasks,
            telemetry_session_factory=telemetry_factory,
        )
    except SpecialtyNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{doctor_id}",
    response_model=DoctorPublic,
    summary="Retrieve full public profile of a doctor by ID",
)
async def get_doctor(
    doctor_id: Annotated[int, Path(ge=1, description="Internal doctor ID.")],
    repo: Annotated[AsyncDoctorRepositoryProtocol, Depends(get_async_doctor_repository)],
) -> DoctorPublic:
    """Return a single doctor profile or 404 if not found."""
    doctor = await repo.get_doctor_by_id(doctor_id)
    if doctor is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Doctor with id={doctor_id} was not found.",
        )
    return doctor
