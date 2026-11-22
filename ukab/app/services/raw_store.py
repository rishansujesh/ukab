from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sqlalchemy import insert

from ukab.app.core.sa_db import get_engine
from ukab.app.models.raw_page import RawPage


def store_raw_page(
    source: str,
    url: str,
    status_code: int,
    content_type: str | None,
    body_text: str,
) -> None:
    sha256 = hashlib.sha256(body_text.encode("utf-8")).hexdigest()

    insert_stmt = insert(RawPage).values(
        source=source,
        url=url,
        fetched_at=datetime.now(timezone.utc),
        http_status=status_code,
        content_type=content_type,
        sha256=sha256,
        content=body_text,
    )

    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(insert_stmt)
