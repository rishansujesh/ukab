from __future__ import annotations

from typing import cast

from sqlalchemy import text

from ukab.app.core.sa_db import get_engine


def get_latest_raw_page(source: str, url: str) -> tuple[str, str]:
    query = text(
        """
        SELECT content, COALESCE(content_type, '') AS content_type
        FROM raw_pages
        WHERE source = :source AND url = :url
        ORDER BY fetched_at DESC
        LIMIT 1
        """
    )

    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(query, {"source": source, "url": url}).mappings().first()

    if row is None:
        raise RuntimeError(
            f"No raw page found for source='{source}' and url='{url}'. Fetch and store it first."
        )

    content_text = cast(str, row["content"])
    content_type = cast(str, row["content_type"])
    return content_text, content_type
