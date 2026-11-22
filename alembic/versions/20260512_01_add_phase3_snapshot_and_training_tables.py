"""add phase3 snapshot and training feature tables

Revision ID: 20260512_01
Revises: 20260506_02
Create Date: 2026-05-12 00:00:00

"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20260512_01"
down_revision: Union[str, Sequence[str], None] = "20260506_02"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "fighter_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("fighter_id", sa.Integer(), nullable=False),
        sa.Column("as_of_event_id", sa.Integer(), nullable=True),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("prior_bouts_count", sa.Integer(), nullable=False),
        sa.Column("prior_wins", sa.Integer(), nullable=False),
        sa.Column("prior_losses", sa.Integer(), nullable=False),
        sa.Column("prior_draws_or_nc", sa.Integer(), nullable=False),
        sa.Column("prior_ufc_minutes", sa.Float(), nullable=False),
        sa.Column("days_since_last_fight", sa.Integer(), nullable=True),
        sa.Column("age_years", sa.Float(), nullable=True),
        sa.Column("height_cm", sa.Integer(), nullable=True),
        sa.Column("reach_cm", sa.Integer(), nullable=True),
        sa.Column("weight_lb", sa.Integer(), nullable=True),
        sa.Column("stance", sa.String(length=64), nullable=True),
        sa.Column("sig_str_landed_per_min", sa.Float(), nullable=True),
        sa.Column("sig_str_attempted_per_min", sa.Float(), nullable=True),
        sa.Column("sig_str_accuracy_pct", sa.Float(), nullable=True),
        sa.Column("sig_str_absorbed_per_min", sa.Float(), nullable=True),
        sa.Column("sig_str_defense_proxy_pct", sa.Float(), nullable=True),
        sa.Column("sig_str_differential_per_min", sa.Float(), nullable=True),
        sa.Column("kd_for_per_15", sa.Float(), nullable=True),
        sa.Column("kd_against_per_15", sa.Float(), nullable=True),
        sa.Column("td_landed_per_15", sa.Float(), nullable=True),
        sa.Column("td_attempted_per_15", sa.Float(), nullable=True),
        sa.Column("td_accuracy_pct", sa.Float(), nullable=True),
        sa.Column("td_absorbed_per_15", sa.Float(), nullable=True),
        sa.Column("td_defense_proxy_pct", sa.Float(), nullable=True),
        sa.Column("sub_att_per_15", sa.Float(), nullable=True),
        sa.Column("r1_sig_str_landed_per_min", sa.Float(), nullable=True),
        sa.Column("r3_sig_str_landed_per_min", sa.Float(), nullable=True),
        sa.Column("late_vs_early_sig_str_ratio", sa.Float(), nullable=True),
        sa.Column("title_bout_count", sa.Integer(), nullable=False),
        sa.Column("total_rounds_fought", sa.Integer(), nullable=False),
        sa.Column("current_win_streak", sa.Integer(), nullable=False),
        sa.Column("current_loss_streak", sa.Integer(), nullable=False),
        sa.Column("striking_composite_v1", sa.Float(), nullable=True),
        sa.Column("offensive_grappling_composite_v1", sa.Float(), nullable=True),
        sa.Column("defensive_grappling_composite_v1", sa.Float(), nullable=True),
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
        sa.ForeignKeyConstraint(["as_of_event_id"], ["events.id"]),
        sa.ForeignKeyConstraint(["bout_id"], ["bouts.id"]),
        sa.ForeignKeyConstraint(["fighter_id"], ["fighters.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("bout_id", "fighter_id", name="uq_fighter_snapshots_bout_fighter"),
    )
    op.create_index(
        "ix_fighter_snapshots_as_of_date", "fighter_snapshots", ["as_of_date"], unique=False
    )
    op.create_index("ix_fighter_snapshots_bout_id", "fighter_snapshots", ["bout_id"], unique=False)
    op.create_index(
        "ix_fighter_snapshots_fighter_id", "fighter_snapshots", ["fighter_id"], unique=False
    )

    op.create_table(
        "bout_training_features",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("bout_id", sa.Integer(), nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("event_date", sa.Date(), nullable=False),
        sa.Column("fighter_a_id", sa.Integer(), nullable=False),
        sa.Column("fighter_b_id", sa.Integer(), nullable=False),
        sa.Column("label_fighter_a_win", sa.Integer(), nullable=False),
        sa.Column("fighter_a_prior_bouts_count", sa.Integer(), nullable=False),
        sa.Column("fighter_b_prior_bouts_count", sa.Integer(), nullable=False),
        sa.Column("fighter_a_prior_ufc_minutes", sa.Float(), nullable=False),
        sa.Column("fighter_b_prior_ufc_minutes", sa.Float(), nullable=False),
        sa.Column("age_diff", sa.Float(), nullable=True),
        sa.Column("height_cm_diff", sa.Float(), nullable=True),
        sa.Column("reach_cm_diff", sa.Float(), nullable=True),
        sa.Column("prior_bouts_count_diff", sa.Float(), nullable=True),
        sa.Column("prior_ufc_minutes_diff", sa.Float(), nullable=True),
        sa.Column("days_since_last_fight_diff", sa.Float(), nullable=True),
        sa.Column("win_streak_diff", sa.Float(), nullable=True),
        sa.Column("loss_streak_diff", sa.Float(), nullable=True),
        sa.Column("sig_str_landed_per_min_diff", sa.Float(), nullable=True),
        sa.Column("sig_str_absorbed_per_min_diff", sa.Float(), nullable=True),
        sa.Column("sig_str_differential_per_min_diff", sa.Float(), nullable=True),
        sa.Column("sig_str_accuracy_pct_diff", sa.Float(), nullable=True),
        sa.Column("kd_for_per_15_diff", sa.Float(), nullable=True),
        sa.Column("kd_against_per_15_diff", sa.Float(), nullable=True),
        sa.Column("td_landed_per_15_diff", sa.Float(), nullable=True),
        sa.Column("td_accuracy_pct_diff", sa.Float(), nullable=True),
        sa.Column("td_absorbed_per_15_diff", sa.Float(), nullable=True),
        sa.Column("td_defense_proxy_pct_diff", sa.Float(), nullable=True),
        sa.Column("sub_att_per_15_diff", sa.Float(), nullable=True),
        sa.Column("late_vs_early_sig_str_ratio_diff", sa.Float(), nullable=True),
        sa.Column("title_bout_count_diff", sa.Float(), nullable=True),
        sa.Column("total_rounds_fought_diff", sa.Float(), nullable=True),
        sa.Column("striking_composite_v1_diff", sa.Float(), nullable=True),
        sa.Column("offensive_grappling_composite_v1_diff", sa.Float(), nullable=True),
        sa.Column("defensive_grappling_composite_v1_diff", sa.Float(), nullable=True),
        sa.Column("a_td_offense_x_b_td_defense", sa.Float(), nullable=True),
        sa.Column("b_td_offense_x_a_td_defense", sa.Float(), nullable=True),
        sa.Column("a_striking_x_b_striking_defense", sa.Float(), nullable=True),
        sa.Column("b_striking_x_a_striking_defense", sa.Float(), nullable=True),
        sa.Column("reach_diff_x_stance_open_flag", sa.Float(), nullable=True),
        sa.Column("either_low_sample_flag", sa.Boolean(), nullable=False),
        sa.Column("both_low_sample_flag", sa.Boolean(), nullable=False),
        sa.Column("fighter_a_debut_flag", sa.Boolean(), nullable=False),
        sa.Column("fighter_b_debut_flag", sa.Boolean(), nullable=False),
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
        sa.ForeignKeyConstraint(["event_id"], ["events.id"]),
        sa.ForeignKeyConstraint(["fighter_a_id"], ["fighters.id"]),
        sa.ForeignKeyConstraint(["fighter_b_id"], ["fighters.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("bout_id", name="uq_bout_training_features_bout"),
    )
    op.create_index(
        "ix_bout_training_features_bout_id", "bout_training_features", ["bout_id"], unique=False
    )
    op.create_index(
        "ix_bout_training_features_event_date",
        "bout_training_features",
        ["event_date"],
        unique=False,
    )
    op.create_index(
        "ix_bout_training_features_event_id", "bout_training_features", ["event_id"], unique=False
    )
    op.create_index(
        "ix_bout_training_features_fighter_a_id",
        "bout_training_features",
        ["fighter_a_id"],
        unique=False,
    )
    op.create_index(
        "ix_bout_training_features_fighter_b_id",
        "bout_training_features",
        ["fighter_b_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_bout_training_features_fighter_b_id", table_name="bout_training_features")
    op.drop_index("ix_bout_training_features_fighter_a_id", table_name="bout_training_features")
    op.drop_index("ix_bout_training_features_event_id", table_name="bout_training_features")
    op.drop_index("ix_bout_training_features_event_date", table_name="bout_training_features")
    op.drop_index("ix_bout_training_features_bout_id", table_name="bout_training_features")
    op.drop_table("bout_training_features")

    op.drop_index("ix_fighter_snapshots_fighter_id", table_name="fighter_snapshots")
    op.drop_index("ix_fighter_snapshots_bout_id", table_name="fighter_snapshots")
    op.drop_index("ix_fighter_snapshots_as_of_date", table_name="fighter_snapshots")
    op.drop_table("fighter_snapshots")
