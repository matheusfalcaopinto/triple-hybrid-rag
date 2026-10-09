"""Lead routes."""

import csv
import io
from collections.abc import Mapping
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import RoleChecker, get_current_user
from control_plane.db.models.lead import Lead
from control_plane.db.models.user import User
from control_plane.db.session import get_session
from control_plane.schemas.lead import (
    LeadCreate,
    LeadImportResponse,
    LeadResponse,
    LeadsListResponse,
    LeadUpdate,
)

router = APIRouter()

MAX_LEAD_IMPORT_BYTES = 5 * 1024 * 1024
MAX_LEAD_IMPORT_ROWS = 10_000

# Role checkers
require_operator = RoleChecker(["admin", "operator"])
require_viewer = RoleChecker(["admin", "operator", "viewer"])


def _csv_value(row: Mapping[str, str | None], *keys: str) -> str | None:
    for key in keys:
        value = row.get(key)
        if value:
            return value
    return None


@router.get("", response_model=LeadsListResponse)
async def list_leads(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    lead_status: Annotated[str | None, Query(alias="status")] = None,
    source: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> LeadsListResponse:
    """List leads with filters."""
    # Check access
    if not user.is_superuser:
        membership = next(
            (m for m in user.memberships if m.establishment_id == establishment_id),
            None,
        )
        if not membership:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No access to this establishment",
            )

    query = select(Lead).where(Lead.establishment_id == establishment_id)

    if lead_status:
        query = query.where(Lead.status == lead_status)
    if source:
        query = query.where(Lead.source == source)

    # Get total count
    count_query = select(func.count()).select_from(query.subquery())
    total = (await session.execute(count_query)).scalar() or 0

    # Get paginated results
    query = query.order_by(Lead.created_at.desc()).offset(offset).limit(limit)
    result = await session.execute(query)
    leads = result.scalars().all()

    return LeadsListResponse(
        items=[
            LeadResponse(
                id=lead.id,
                establishment_id=lead.establishment_id,
                phone_e164=lead.phone_e164,
                name=lead.name,
                email=lead.email,
                status=lead.status,
                source=lead.source,
                custom_fields=lead.custom_fields,
                notes=lead.notes,
                last_contacted_at=lead.last_contacted_at,
                total_calls=lead.total_calls,
                created_at=lead.created_at,
            )
            for lead in leads
        ],
        total=total,
    )


@router.post("", response_model=LeadResponse, status_code=status.HTTP_201_CREATED)
async def create_lead(
    request: LeadCreate,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
) -> LeadResponse:
    """Create a new lead."""
    # Check operator access
    if not user.is_superuser:
        membership = next(
            (m for m in user.memberships if m.establishment_id == establishment_id),
            None,
        )
        if not membership or membership.role not in ["admin", "operator"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operator access required",
            )

    lead = Lead(
        id=f"lead_{uuid4().hex[:12]}",
        establishment_id=establishment_id,
        phone_e164=request.phone_e164,
        name=request.name,
        email=request.email,
        source=request.source,
        custom_fields=request.custom_fields,
        notes=request.notes,
        status="new",
    )
    session.add(lead)
    await session.flush()

    return LeadResponse(
        id=lead.id,
        establishment_id=lead.establishment_id,
        phone_e164=lead.phone_e164,
        name=lead.name,
        email=lead.email,
        status=lead.status,
        source=lead.source,
        custom_fields=lead.custom_fields,
        notes=lead.notes,
        last_contacted_at=lead.last_contacted_at,
        total_calls=lead.total_calls,
        created_at=lead.created_at,
    )


@router.post("/import", response_model=LeadImportResponse, status_code=status.HTTP_202_ACCEPTED)
async def import_leads(
    file: Annotated[UploadFile, File()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
) -> LeadImportResponse:
    """Import leads from CSV file."""
    # Check operator access
    if not user.is_superuser:
        membership = next(
            (m for m in user.memberships if m.establishment_id == establishment_id),
            None,
        )
        if not membership or membership.role not in ["admin", "operator"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operator access required",
            )

    # Validate file type
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be a CSV",
        )

    # Bound untrusted imports before decoding/parsing or allocating rows.
    content = await file.read(MAX_LEAD_IMPORT_BYTES + 1)
    if len(content) > MAX_LEAD_IMPORT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"CSV file must be {MAX_LEAD_IMPORT_BYTES} bytes or smaller",
        )

    leads: list[Lead] = []
    previous_field_limit = csv.field_size_limit()
    try:
        if previous_field_limit < MAX_LEAD_IMPORT_BYTES:
            csv.field_size_limit(MAX_LEAD_IMPORT_BYTES)
        decoded = content.decode("utf-8-sig")
        rows = csv.DictReader(io.StringIO(decoded), strict=True)
        job_id = f"job_{uuid4().hex[:12]}"

        for row_number, row in enumerate(rows, start=1):
            if row_number > MAX_LEAD_IMPORT_ROWS:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"CSV file must contain {MAX_LEAD_IMPORT_ROWS} rows or fewer",
                )
            if None in row:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Malformed CSV file: unexpected extra columns",
                )

            phone = _csv_value(row, "phone", "phone_e164", "Phone")
            if not phone:
                continue

            # Normalize phone number
            if not phone.startswith("+"):
                phone = f"+{phone}"

            source = _csv_value(row, "source", "Source") or "csv_import"
            notes = _csv_value(row, "notes", "Notes")
            custom_fields = {
                k: v
                for k, v in row.items()
                if k.lower() not in ["phone", "phone_e164", "name", "email", "source", "notes"]
            }
            leads.append(
                Lead(
                    id=f"lead_{uuid4().hex[:12]}",
                    establishment_id=establishment_id,
                    phone_e164=phone,
                    name=_csv_value(row, "name", "Name"),
                    email=_csv_value(row, "email", "Email"),
                    source=source,
                    import_job_id=job_id,
                    status="new",
                    custom_fields=custom_fields,
                    notes=notes,
                )
            )
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded",
        )
    except csv.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Malformed CSV file: {exc}",
        )
    finally:
        csv.field_size_limit(previous_field_limit)

    session.add_all(leads)
    await session.flush()

    return LeadImportResponse(
        job_id=job_id,
        status="accepted",
    )


@router.patch("/{lead_id}", response_model=LeadResponse)
async def update_lead(
    lead_id: Annotated[str, Path()],
    request: LeadUpdate,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> LeadResponse:
    """Update a lead."""
    result = await session.execute(
        select(Lead).where(Lead.id == lead_id)
    )
    lead = result.scalar_one_or_none()

    if not lead:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Lead not found",
        )

    # Check access
    if not user.is_superuser:
        membership = next(
            (m for m in user.memberships if m.establishment_id == lead.establishment_id),
            None,
        )
        if not membership or membership.role not in ["admin", "operator"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Operator access required",
            )

    if request.name is not None:
        lead.name = request.name
    if request.email is not None:
        lead.email = request.email
    if request.status is not None:
        lead.status = request.status
    if request.custom_fields is not None:
        lead.custom_fields = request.custom_fields
    if request.notes is not None:
        lead.notes = request.notes

    await session.flush()

    return LeadResponse(
        id=lead.id,
        establishment_id=lead.establishment_id,
        phone_e164=lead.phone_e164,
        name=lead.name,
        email=lead.email,
        status=lead.status,
        source=lead.source,
        custom_fields=lead.custom_fields,
        notes=lead.notes,
        last_contacted_at=lead.last_contacted_at,
        total_calls=lead.total_calls,
        created_at=lead.created_at,
    )
