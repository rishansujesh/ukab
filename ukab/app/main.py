from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ukab.app.core.db import db_select_one

app = FastAPI()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/db/health", response_model=None)
def db_health() -> JSONResponse | dict[str, str]:
    try:
        db_select_one()
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "db": "error", "detail": str(exc)},
        )

    return {"status": "ok", "db": "ok"}
