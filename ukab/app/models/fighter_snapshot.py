from __future__ import annotations

from datetime import date

from sqlalchemy import Date, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class FighterSnapshot(TimestampMixin, Base):
    __tablename__ = "fighter_snapshots"
    __table_args__ = (
        UniqueConstraint("bout_id", "fighter_id", name="uq_fighter_snapshots_bout_fighter"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(ForeignKey("bouts.id"), nullable=False, index=True)
    fighter_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    as_of_event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"), nullable=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)

    prior_bouts_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prior_wins: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prior_losses: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prior_draws_or_nc: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prior_ufc_minutes: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    days_since_last_fight: Mapped[int | None] = mapped_column(Integer, nullable=True)

    age_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    height_cm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reach_cm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    weight_lb: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stance: Mapped[str | None] = mapped_column(String(64), nullable=True)

    sig_str_landed_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_attempted_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_accuracy_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_absorbed_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_defense_proxy_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sig_str_differential_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    kd_for_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)
    kd_against_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)

    td_landed_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_attempted_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_accuracy_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_absorbed_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_defense_proxy_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sub_att_per_15: Mapped[float | None] = mapped_column(Float, nullable=True)

    r1_sig_str_landed_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    r3_sig_str_landed_per_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    late_vs_early_sig_str_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)

    title_bout_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_rounds_fought: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_win_streak: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_loss_streak: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    striking_composite_v1: Mapped[float | None] = mapped_column(Float, nullable=True)
    offensive_grappling_composite_v1: Mapped[float | None] = mapped_column(Float, nullable=True)
    defensive_grappling_composite_v1: Mapped[float | None] = mapped_column(Float, nullable=True)
