from __future__ import annotations

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text, false
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class Bout(TimestampMixin, Base):
    __tablename__ = "bouts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ufcstats_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), nullable=False, index=True)
    fighter_a_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    fighter_b_id: Mapped[int] = mapped_column(ForeignKey("fighters.id"), nullable=False, index=True)
    weight_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scheduled_rounds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_title_fight: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    winner_fighter_id: Mapped[int | None] = mapped_column(ForeignKey("fighters.id"), nullable=True)
    method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    round_ended: Mapped[int | None] = mapped_column(Integer, nullable=True)
    time_ended_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    time_format: Mapped[str | None] = mapped_column(String(128), nullable=True)
    referee: Mapped[str | None] = mapped_column(String(128), nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
