"""add fighter profile stats columns

Revision ID: 20260506_01
Revises: 20260414_03
Create Date: 2026-05-06 00:00:00

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260506_01"
down_revision: Union[str, Sequence[str], None] = "20260414_03"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("fighters", sa.Column("weight_lb", sa.Integer(), nullable=True))
    op.add_column("fighters", sa.Column("slpm", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("str_acc_pct", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("sapm", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("str_def_pct", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("td_avg", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("td_acc_pct", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("td_def_pct", sa.Float(), nullable=True))
    op.add_column("fighters", sa.Column("sub_avg", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("fighters", "sub_avg")
    op.drop_column("fighters", "td_def_pct")
    op.drop_column("fighters", "td_acc_pct")
    op.drop_column("fighters", "td_avg")
    op.drop_column("fighters", "str_def_pct")
    op.drop_column("fighters", "sapm")
    op.drop_column("fighters", "str_acc_pct")
    op.drop_column("fighters", "slpm")
    op.drop_column("fighters", "weight_lb")
