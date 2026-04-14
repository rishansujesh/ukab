from __future__ import annotations

import psycopg

from ukab.app.core.settings import get_database_url


def db_select_one() -> int:
    database_url = get_database_url()
    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1;")
            row = cursor.fetchone()

    if row is None:
        raise RuntimeError("SELECT 1 returned no rows.")

    value = int(row[0])
    if value != 1:
        raise RuntimeError(f"Unexpected DB smoke value: {value}")
    return value
