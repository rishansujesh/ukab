"""add sig strike breakdown tables

Revision ID: 20260414_03
Revises: 20260414_02
Create Date: 2026-04-14 00:00:02

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260414_03"
down_revision: Union[str, Sequence[str], None] = "20260414_02"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sig_strikes_by_target_round",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("fighter_id", sa.Integer(), nullable=False),
        sa.Column("round_num", sa.Integer(), nullable=False),
        sa.Column("head_landed", sa.Integer(), nullable=True),
        sa.Column("head_attempted", sa.Integer(), nullable=True),
        sa.Column("body_landed", sa.Integer(), nullable=True),
        sa.Column("body_attempted", sa.Integer(), nullable=True),
        sa.Column("leg_landed", sa.Integer(), nullable=True),
        sa.Column("leg_attempted", sa.Integer(), nullable=True),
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
            name="uq_sig_strikes_by_target_round_bout_fighter_round",
        ),
    )
    op.create_index(
        "ix_sig_strikes_by_target_round_bout_id",
        "sig_strikes_by_target_round",
        ["bout_id"],
        unique=False,
    )
    op.create_index(
        "ix_sig_strikes_by_target_round_fighter_bout",
        "sig_strikes_by_target_round",
        ["fighter_id", "bout_id"],
        unique=False,
    )
    op.create_index(
        "ix_sig_strikes_by_target_round_fighter_id",
        "sig_strikes_by_target_round",
        ["fighter_id"],
        unique=False,
    )

    op.create_table(
        "sig_strikes_by_position_round",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("fighter_id", sa.Integer(), nullable=False),
        sa.Column("round_num", sa.Integer(), nullable=False),
        sa.Column("distance_landed", sa.Integer(), nullable=True),
        sa.Column("distance_attempted", sa.Integer(), nullable=True),
        sa.Column("clinch_landed", sa.Integer(), nullable=True),
        sa.Column("clinch_attempted", sa.Integer(), nullable=True),
        sa.Column("ground_landed", sa.Integer(), nullable=True),
        sa.Column("ground_attempted", sa.Integer(), nullable=True),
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
            name="uq_sig_strikes_by_position_round_bout_fighter_round",
        ),
    )
    op.create_index(
        "ix_sig_strikes_by_position_round_bout_id",
        "sig_strikes_by_position_round",
        ["bout_id"],
        unique=False,
    )
    op.create_index(
        "ix_sig_strikes_by_position_round_fighter_bout",
        "sig_strikes_by_position_round",
        ["fighter_id", "bout_id"],
        unique=False,
    )
    op.create_index(
        "ix_sig_strikes_by_position_round_fighter_id",
        "sig_strikes_by_position_round",
        ["fighter_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_sig_strikes_by_position_round_fighter_id",
        table_name="sig_strikes_by_position_round",
    )
    op.drop_index(
        "ix_sig_strikes_by_position_round_fighter_bout",
        table_name="sig_strikes_by_position_round",
    )
    op.drop_index(
        "ix_sig_strikes_by_position_round_bout_id",
        table_name="sig_strikes_by_position_round",
    )
    op.drop_table("sig_strikes_by_position_round")

    op.drop_index(
        "ix_sig_strikes_by_target_round_fighter_id",
        table_name="sig_strikes_by_target_round",
    )
    op.drop_index(
        "ix_sig_strikes_by_target_round_fighter_bout",
        table_name="sig_strikes_by_target_round",
    )
    op.drop_index(
        "ix_sig_strikes_by_target_round_bout_id",
        table_name="sig_strikes_by_target_round",
    )
    op.drop_table("sig_strikes_by_target_round")
