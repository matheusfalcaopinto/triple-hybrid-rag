"""Lead CSV import API tests."""

from __future__ import annotations

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.jwt import create_access_token
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.lead import Lead
from control_plane.db.models.user import EstablishmentUser, User

MAX_IMPORT_BYTES = 5 * 1024 * 1024
MAX_IMPORT_ROWS = 10_000


async def _seed_operator(
    session: AsyncSession,
    *,
    user_id: str = "usr_lead_import",
    establishment_id: str = "est_lead_import",
) -> tuple[str, str, dict[str, str]]:
    establishment = Establishment(
        id=establishment_id,
        name="Lead Import Clinic",
        timezone="UTC",
        locale="en-US",
    )
    user = User(
        id=user_id,
        email="lead-import@example.com",
        hashed_password="unused",
        display_name="Lead Import Operator",
        default_establishment_id=establishment_id,
    )
    membership = EstablishmentUser(
        id="eu_lead_import",
        establishment_id=establishment_id,
        user_id=user_id,
        role="operator",
    )
    session.add_all([establishment, user, membership])
    await session.flush()
    token = create_access_token({"sub": user_id})
    return user_id, establishment_id, {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_import_leads_maps_source_notes_and_preserves_quoted_fields(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """CSV source/notes columns must populate Lead fields, not custom_fields."""
    _, establishment_id, headers = await _seed_operator(db_session)
    csv_body = (
        "phone,name,email,source,notes,segment\n"
        '+15551234567,"Doe, Jane\nVIP",jane@example.com,webform,'
        '"Line 1\nLine 2",gold\n'
    )

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", csv_body.encode("utf-8"), "text/csv")},
    )

    assert response.status_code == 202
    lead = await db_session.scalar(select(Lead).where(Lead.establishment_id == establishment_id))
    assert lead is not None
    assert lead.phone_e164 == "+15551234567"
    assert lead.name == "Doe, Jane\nVIP"
    assert lead.email == "jane@example.com"
    assert lead.source == "webform"
    assert lead.notes == "Line 1\nLine 2"
    assert lead.custom_fields == {"segment": "gold"}


@pytest.mark.asyncio
async def test_import_leads_accepts_utf8_bom_headers(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """UTF-8 BOM files exported by spreadsheets should still map the phone header."""
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_bom",
        establishment_id="est_lead_import_bom",
    )
    csv_body = "phone,name\n15559876543,Bom Lead\n"

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", csv_body.encode("utf-8-sig"), "text/csv")},
    )

    assert response.status_code == 202
    lead = await db_session.scalar(select(Lead).where(Lead.establishment_id == establishment_id))
    assert lead is not None
    assert lead.phone_e164 == "+15559876543"
    assert lead.name == "Bom Lead"
    assert lead.source == "csv_import"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_detail"),
    [
        (b"\xff\xfe\xfd", "CSV file must be UTF-8 encoded"),
        (b'phone,name\n+15551234567,"unterminated', "Malformed CSV file"),
    ],
)
async def test_import_leads_rejects_invalid_csv_as_4xx(
    client: AsyncClient,
    db_session: AsyncSession,
    payload: bytes,
    expected_detail: str,
) -> None:
    """Bad import content should fail as client input, not an internal error."""
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id=f"usr_{abs(hash(payload))}",
        establishment_id=f"est_{abs(hash(payload))}",
    )

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload, "text/csv")},
    )

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


@pytest.mark.asyncio
async def test_import_leads_rejects_oversized_payload_before_persistence(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_oversized_bytes",
        establishment_id="est_lead_import_oversized_bytes",
    )
    payload = b"phone,name\n+15551234567,Ada\n" + (b"#" * MAX_IMPORT_BYTES)

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload, "text/csv")},
    )

    assert response.status_code == 413
    assert await db_session.scalar(select(func.count(Lead.id))) == 0


@pytest.mark.asyncio
async def test_import_leads_accepts_exact_byte_boundary(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_exact_bytes",
        establishment_id="est_lead_import_exact_bytes",
    )
    prefix = "phone,notes\n+15551234567,"
    suffix = "\n"
    filler = "x" * (MAX_IMPORT_BYTES - len(prefix.encode()) - len(suffix.encode()))
    payload = f"{prefix}{filler}{suffix}".encode()

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload, "text/csv")},
    )

    assert len(payload) == MAX_IMPORT_BYTES
    assert response.status_code == 202
    assert await db_session.scalar(select(func.count(Lead.id))) == 1


@pytest.mark.asyncio
async def test_import_leads_rejects_too_many_rows_without_partial_persistence(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_oversized_rows",
        establishment_id="est_lead_import_oversized_rows",
    )
    payload = "phone\n" + "".join(f"+1555{row:07d}\n" for row in range(MAX_IMPORT_ROWS + 1))

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload.encode(), "text/csv")},
    )

    assert response.status_code == 413
    assert await db_session.scalar(select(func.count(Lead.id))) == 0


@pytest.mark.asyncio
async def test_import_leads_accepts_exact_row_boundary(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_exact_rows",
        establishment_id="est_lead_import_exact_rows",
    )
    payload = "phone\n" + "".join(f"+1555{row:07d}\n" for row in range(MAX_IMPORT_ROWS))

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload.encode(), "text/csv")},
    )

    assert response.status_code == 202
    assert await db_session.scalar(select(func.count(Lead.id))) == MAX_IMPORT_ROWS


@pytest.mark.asyncio
async def test_import_leads_malformed_late_row_does_not_leave_partial_leads(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    _, establishment_id, headers = await _seed_operator(
        db_session,
        user_id="usr_lead_import_late_malformed",
        establishment_id="est_lead_import_late_malformed",
    )
    payload = "phone,name\n+15551234567,Valid\n+15557654321,Bad,extra\n"

    response = await client.post(
        f"/api/v1/leads/import?establishment_id={establishment_id}",
        headers=headers,
        files={"file": ("leads.csv", payload.encode(), "text/csv")},
    )

    assert response.status_code == 400
    assert "unexpected extra columns" in response.json()["detail"]
    assert await db_session.scalar(select(func.count(Lead.id))) == 0
