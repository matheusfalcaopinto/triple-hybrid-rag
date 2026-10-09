"""add active crm binding uniqueness

Revision ID: 1a2b3c4d5e6f
Revises: c7d8e9f0a1b2
Create Date: 2026-08-25 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "1a2b3c4d5e6f"
down_revision: str | None = "c7d8e9f0a1b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "uq_establishment_crm_bindings_one_active_establishment",
        "establishment_crm_bindings",
        ["establishment_id"],
        unique=True,
        postgresql_where=sa.text("is_active IS TRUE"),
        sqlite_where=sa.text("is_active IS TRUE"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_establishment_crm_bindings_one_active_establishment",
        table_name="establishment_crm_bindings",
    )
