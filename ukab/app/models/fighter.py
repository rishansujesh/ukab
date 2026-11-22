from __future__ import annotations

from datetime import date

from sqlalchemy import Date, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from ukab.app.models.base import Base, TimestampMixin


class Fighter(TimestampMixin, Base):
    __tablename__ = "fighters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ufcstats_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    height_cm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    weight_lb: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reach_cm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stance: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dob: Mapped[date | None] = mapped_column(Date, nullable=True)
    slpm: Mapped[float | None] = mapped_column(Float, nullable=True)
    str_acc_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sapm: Mapped[float | None] = mapped_column(Float, nullable=True)
    str_def_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_acc_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    td_def_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sub_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
