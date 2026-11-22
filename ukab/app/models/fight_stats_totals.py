from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class FightStatsTotals(TimestampMixin, Base):
    __tablename__ = "fight_stats_totals"
    __table_args__ = (
        UniqueConstraint("bout_id", "fighter_id", name="uq_fight_stats_totals_bout_fighter"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(ForeignKey("bouts.id"), nullable=False, index=True)
    fighter_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    kd: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sig_str_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sig_str_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_str_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_str_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    td_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    td_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sub_attempts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reversals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ctrl_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    time_fought_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
