from __future__ import annotations

from datetime import date

from sqlalchemy import Boolean, Date, Float, ForeignKey, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class BoutTrainingFeature(TimestampMixin, Base):
    __tablename__ = "bout_training_features"
    __table_args__ = (UniqueConstraint("bout_id", name="uq_bout_training_features_bout"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(ForeignKey("bouts.id"), nullable=False, index=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), nullable=False, index=True)
    event_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    fighter_a_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    fighter_b_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    label_fighter_a_win: Mapped[int] = mapped_column(Integer, nullable=False)

    fighter_a_prior_bouts_count: Mapped[int] = mapped_column(Integer, nullable=False)
    fighter_b_prior_bouts_count: Mapped[int] = mapped_column(Integer, nullable=False)
    fighter_a_prior_ufc_minutes: Mapped[float] = mapped_column(Float, nullable=False)
    fighter_b_prior_ufc_minutes: Mapped[float] = mapped_column(Float, nullable=False)

    age_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    height_cm_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    reach_cm_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    prior_bouts_count_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    prior_ufc_minutes_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    days_since_last_fight_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    win_streak_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    loss_streak_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_landed_per_min_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_absorbed_per_min_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_differential_per_min_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_accuracy_pct_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    kd_for_per_15_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    kd_against_per_15_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_landed_per_15_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_accuracy_pct_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_absorbed_per_15_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_defense_proxy_pct_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    sub_att_per_15_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    late_vs_early_sig_str_ratio_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    title_bout_count_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_rounds_fought_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    striking_composite_v1_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    offensive_grappling_composite_v1_diff: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    defensive_grappling_composite_v1_diff: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    a_td_offense_x_b_td_defense: Mapped[float | None] = mapped_column(Float, nullable=True)
    b_td_offense_x_a_td_defense: Mapped[float | None] = mapped_column(Float, nullable=True)
    a_striking_x_b_striking_defense: Mapped[float | None] = mapped_column(Float, nullable=True)
    b_striking_x_a_striking_defense: Mapped[float | None] = mapped_column(Float, nullable=True)
    reach_diff_x_stance_open_flag: Mapped[float | None] = mapped_column(Float, nullable=True)

    either_low_sample_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    both_low_sample_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fighter_a_debut_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fighter_b_debut_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
