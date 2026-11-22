from __future__ import annotations

from sqlalchemy import Engine, create_engine

from ukab.app.core.settings import get_sqlalchemy_database_url


def get_engine() -> Engine:
    return create_engine(get_sqlalchemy_database_url(), future=True)
