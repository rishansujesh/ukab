from __future__ import annotations

from sqlalchemy import ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class SigStrikesByTargetRound(TimestampMixin, Base):
    __tablename__ = "sig_strikes_by_target_round"
    __table_args__ = (
        UniqueConstraint(
            "bout_id",
            "fighter_id",
            "round_num",
            name="uq_sig_strikes_by_target_round_bout_fighter_round",
        ),
        Index("ix_sig_strikes_by_target_round_fighter_bout", "fighter_id", "bout_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(ForeignKey("bouts.id"), nullable=False, index=True)
    fighter_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    round_num: Mapped[int] = mapped_column(Integer, nullable=False)
    head_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    head_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    body_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    body_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    leg_landed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    leg_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
