"""add bout result metadata columns

Revision ID: 20260506_02
Revises: 20260506_01
Create Date: 2026-05-06 00:00:01

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260506_02"
down_revision: Union[str, Sequence[str], None] = "20260506_01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("bouts", sa.Column("time_format", sa.String(length=128), nullable=True))
    op.add_column("bouts", sa.Column("referee", sa.String(length=128), nullable=True))
    op.add_column("bouts", sa.Column("details", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("bouts", "details")
    op.drop_column("bouts", "referee")
    op.drop_column("bouts", "time_format")
