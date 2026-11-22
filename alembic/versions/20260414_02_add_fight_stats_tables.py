"""add fight stats round and totals tables

Revision ID: 20260414_02
Revises: 20260414_01
Create Date: 2026-04-14 00:00:01

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260414_02"
down_revision: Union[str, Sequence[str], None] = "20260414_01"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "fight_stats_round",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("fighter_id", sa.Integer(), nullable=False),
        sa.Column("round_num", sa.Integer(), nullable=False),
        sa.Column("kd", sa.Integer(), nullable=True),
        sa.Column("sig_str_landed", sa.Integer(), nullable=True),
        sa.Column("sig_str_attempted", sa.Integer(), nullable=True),
        sa.Column("total_str_landed", sa.Integer(), nullable=True),
        sa.Column("total_str_attempted", sa.Integer(), nullable=True),
        sa.Column("td_landed", sa.Integer(), nullable=True),
        sa.Column("td_attempted", sa.Integer(), nullable=True),
        sa.Column("sub_attempts", sa.Integer(), nullable=True),
        sa.Column("reversals", sa.Integer(), nullable=True),
        sa.Column("ctrl_seconds", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["bout_id"], ["bouts.id"]),
        sa.ForeignKeyConstraint(["fighter_id"], ["fighters.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "bout_id",
            "fighter_id",
            "round_num",
            name="uq_fight_stats_round_bout_fighter_round",
        ),
    )
    op.create_index("ix_fight_stats_round_bout_id", "fight_stats_round", ["bout_id"], unique=False)
    op.create_index(
        "ix_fight_stats_round_fighter_bout",
        "fight_stats_round",
        ["fighter_id", "bout_id"],
        unique=False,
    )
    op.create_index(
        "ix_fight_stats_round_fighter_id",
        "fight_stats_round",
        ["fighter_id"],
        unique=False,
    )

    op.create_table(
        "fight_stats_totals",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("fighter_id", sa.Integer(), nullable=False),
        sa.Column("kd", sa.Integer(), nullable=True),
        sa.Column("sig_str_landed", sa.Integer(), nullable=True),
        sa.Column("sig_str_attempted", sa.Integer(), nullable=True),
        sa.Column("total_str_landed", sa.Integer(), nullable=True),
        sa.Column("total_str_attempted", sa.Integer(), nullable=True),
        sa.Column("td_landed", sa.Integer(), nullable=True),
        sa.Column("td_attempted", sa.Integer(), nullable=True),
        sa.Column("sub_attempts", sa.Integer(), nullable=True),
        sa.Column("reversals", sa.Integer(), nullable=True),
        sa.Column("ctrl_seconds", sa.Integer(), nullable=True),
        sa.Column("time_fought_seconds", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["bout_id"], ["bouts.id"]),
        sa.ForeignKeyConstraint(["fighter_id"], ["fighters.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("bout_id", "fighter_id", name="uq_fight_stats_totals_bout_fighter"),
    )
    op.create_index(
        "ix_fight_stats_totals_bout_id", "fight_stats_totals", ["bout_id"], unique=False
    )
    op.create_index(
        "ix_fight_stats_totals_fighter_id",
        "fight_stats_totals",
        ["fighter_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_fight_stats_totals_fighter_id", table_name="fight_stats_totals")
    op.drop_index("ix_fight_stats_totals_bout_id", table_name="fight_stats_totals")
    op.drop_table("fight_stats_totals")

    op.drop_index("ix_fight_stats_round_fighter_id", table_name="fight_stats_round")
    op.drop_index("ix_fight_stats_round_fighter_bout", table_name="fight_stats_round")
    op.drop_index("ix_fight_stats_round_bout_id", table_name="fight_stats_round")
    op.drop_table("fight_stats_round")
