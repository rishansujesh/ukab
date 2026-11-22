"""create core canonical tables

Revision ID: 20260414_01
Revises:
Create Date: 2026-04-14 00:00:00

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260414_01"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "fighters",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ufcstats_id", sa.String(length=64), nullable=True),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("height_cm", sa.Integer(), nullable=True),
        sa.Column("reach_cm", sa.Integer(), nullable=True),
        sa.Column("stance", sa.String(length=64), nullable=True),
        sa.Column("dob", sa.Date(), nullable=True),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ufcstats_id"),
    )
    op.create_index("ix_fighters_full_name", "fighters", ["full_name"], unique=False)

    op.create_table(
        "events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ufcstats_id", sa.String(length=64), nullable=True),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("event_date", sa.Date(), nullable=False),
        sa.Column("location", sa.String(length=255), nullable=True),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ufcstats_id"),
    )
    op.create_index("ix_events_event_date", "events", ["event_date"], unique=False)

    op.create_table(
        "raw_pages",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("content_type", sa.String(length=255), nullable=True),
        sa.Column("sha256", sa.String(length=64), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_raw_pages_fetched_at", "raw_pages", ["fetched_at"], unique=False)
    op.create_index("ix_raw_pages_sha256", "raw_pages", ["sha256"], unique=False)
    op.create_index("ix_raw_pages_source", "raw_pages", ["source"], unique=False)
    op.create_index("ix_raw_pages_source_url", "raw_pages", ["source", "url"], unique=False)

    op.create_table(
        "bouts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ufcstats_id", sa.String(length=64), nullable=True),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("fighter_a_id", sa.Integer(), nullable=False),
        sa.Column("fighter_b_id", sa.Integer(), nullable=False),
        sa.Column("weight_class", sa.String(length=64), nullable=True),
        sa.Column("scheduled_rounds", sa.Integer(), nullable=True),
        sa.Column("is_title_fight", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("winner_fighter_id", sa.Integer(), nullable=True),
        sa.Column("method", sa.String(length=64), nullable=True),
        sa.Column("round_ended", sa.Integer(), nullable=True),
        sa.Column("time_ended_seconds", sa.Integer(), nullable=True),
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
        sa.ForeignKeyConstraint(["event_id"], ["events.id"]),
        sa.ForeignKeyConstraint(["fighter_a_id"], ["fighters.id"]),
        sa.ForeignKeyConstraint(["fighter_b_id"], ["fighters.id"]),
        sa.ForeignKeyConstraint(["winner_fighter_id"], ["fighters.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ufcstats_id"),
    )
    op.create_index("ix_bouts_event_id", "bouts", ["event_id"], unique=False)
    op.create_index("ix_bouts_fighter_a_id", "bouts", ["fighter_a_id"], unique=False)
    op.create_index("ix_bouts_fighter_b_id", "bouts", ["fighter_b_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_bouts_fighter_b_id", table_name="bouts")
    op.drop_index("ix_bouts_fighter_a_id", table_name="bouts")
    op.drop_index("ix_bouts_event_id", table_name="bouts")
    op.drop_table("bouts")

    op.drop_index("ix_raw_pages_source_url", table_name="raw_pages")
    op.drop_index("ix_raw_pages_source", table_name="raw_pages")
    op.drop_index("ix_raw_pages_sha256", table_name="raw_pages")
    op.drop_index("ix_raw_pages_fetched_at", table_name="raw_pages")
    op.drop_table("raw_pages")

    op.drop_index("ix_events_event_date", table_name="events")
    op.drop_table("events")

    op.drop_index("ix_fighters_full_name", table_name="fighters")
    op.drop_table("fighters")
