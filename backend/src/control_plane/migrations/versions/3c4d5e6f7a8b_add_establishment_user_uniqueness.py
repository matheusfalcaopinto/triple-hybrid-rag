"""add establishment user uniqueness

Revision ID: 3c4d5e6f7a8b
Revises: 2b3c4d5e6f7a
Create Date: 2026-09-05 20:20:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op

revision: str = "3c4d5e6f7a8b"
down_revision: str | None = "2b3c4d5e6f7a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql" or context.is_offline_mode():
        op.execute(
            """
            DO $$
            BEGIN
                IF EXISTS (
                    SELECT 1
                    FROM establishment_users
                    GROUP BY establishment_id, user_id
                    HAVING COUNT(*) > 1
                ) THEN
                    RAISE EXCEPTION
                        'duplicate establishment_users rows must be resolved before adding uq_establishment_users_establishment_user';
                END IF;
            END
            $$;
            """
        )
    else:
        duplicate_count = bind.execute(
            sa.text(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT 1
                    FROM establishment_users
                    GROUP BY establishment_id, user_id
                    HAVING COUNT(*) > 1
                ) duplicate_memberships
                """
            )
        ).scalar_one()
        if duplicate_count:
            raise RuntimeError(
                "duplicate establishment_users rows must be resolved before adding "
                "uq_establishment_users_establishment_user"
            )

    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("establishment_users") as batch_op:
            batch_op.create_unique_constraint(
                "uq_establishment_users_establishment_user",
                ["establishment_id", "user_id"],
            )
    else:
        op.create_unique_constraint(
            "uq_establishment_users_establishment_user",
            "establishment_users",
            ["establishment_id", "user_id"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("establishment_users") as batch_op:
            batch_op.drop_constraint(
                "uq_establishment_users_establishment_user",
                type_="unique",
            )
    else:
        op.drop_constraint(
            "uq_establishment_users_establishment_user",
            "establishment_users",
            type_="unique",
        )
