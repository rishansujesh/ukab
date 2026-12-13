"""Local dashboard and the on-demand model refresh workflow."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Any

import joblib
from fastapi import APIRouter, HTTPException
from fastapi import Path as RoutePath
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ukab.app.dashboard import model, sources
from ukab.app.dashboard.ledger import Ledger, score_forecast

logger = logging.getLogger(__name__)
router = APIRouter()
WEB = Path(__file__).resolve().parents[1] / "web"
FeedId = Annotated[str, RoutePath(pattern=r"^[0-9a-f]{16}$")]


def today() -> date:
    return datetime.now(sources.EASTERN).date()


class Dashboard:
    def __init__(self, directory: Path) -> None:
        self.path = directory / "model.joblib"
        self.ledger = Ledger(directory / "forecasts.sqlite3")
        self.feed = sources.UFCStats(directory / "ufcstats")
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ukab-model")
        self.active: model.ActiveModel | None = None
        self.job: dict[str, Any] = {"status": "idle", "message": None}
        self.cached: tuple[float, list[dict[str, Any]], str | None] = (0, [], None)

    def active_model(self) -> model.ActiveModel:
        with self.lock:
            if self.active is None:
                if self.path.exists():
                    data = joblib.load(self.path)
                    self.active = model.ActiveModel(data["state"], data["history"])
                else:
                    self.active = model.initial(today())
            return self.active

    def schedule(self) -> tuple[list[dict[str, Any]], str | None]:
        last, cached, warning = self.cached
        if monotonic() - last < 60:
            return cached, warning
        day = today()
        cards, warning = self.feed.schedule(day - timedelta(days=45), day + timedelta(days=92))
        self.ledger.settle(cards)
        self.cached = (monotonic(), cards, warning)
        return cards, warning

    def card(self, event_id: str, *, fresh: bool = False) -> dict[str, Any]:
        cards, warning = self.schedule()
        summary = next((c for c in cards if c["id"] == event_id), None)
        if summary is None:
            raise HTTPException(503 if warning else 404, warning or "UFCStats card not found.")
        try:
            card, live = self.feed.detail(summary, fresh=fresh)
        except sources.FeedError as exc:
            raise HTTPException(503, str(exc)) from exc
        if fresh and not live and card["day"] <= today().isoformat():
            raise HTTPException(503, "The same-day matchup could not be refreshed from UFCStats.")
        self.ledger.settle([card])
        return card

    def matchup(
        self,
        event_id: str,
        fight_id: str,
        *,
        fetch_fresh: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        card = self.card(event_id, fresh=fetch_fresh)
        fight = next((x for x in card["fights"] if x["id"] == fight_id), None)
        if fight is None:
            raise HTTPException(404, "Matchup not found on that card.")
        return card, fight

    def report(self, fight: dict[str, Any], forecast: dict[str, Any] | None) -> dict[str, Any]:
        result = None
        if forecast and [f["id"] for f in forecast["fighters"]] != [
            f["id"] for f in fight["fighters"]
        ]:
            forecast = None
        if forecast and fight["winner"] is not None:
            result = {"ukab": score_forecast(forecast, fight["winner"], "ukab")}
            if forecast["blend_a"] is not None:
                result["blend"] = score_forecast(forecast, fight["winner"], "blend")
        return {"fight": fight, "forecast": forecast, "result": result}

    def status(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.job)

    def refresh(self) -> dict[str, Any]:
        with self.lock:
            if self.job["status"] != "running":
                self.job = {"status": "running", "message": "Checking completed UFCStats cards"}
                self.executor.submit(self._refresh)
            return dict(self.job)

    def _stage(self, message: str) -> None:
        with self.lock:
            self.job = {"status": "running", "message": message}

    def _refresh(self) -> None:
        try:
            active = self.active_model()
            through = today()
            local, warning = model.local_history(through - timedelta(days=1))
            latest = max(b["day"] for b in local[0])
            pending = self.ledger.unsettled_days()
            start = min(latest + timedelta(days=1), through - timedelta(days=10))
            if pending:
                start = min(start, date.fromisoformat(pending[0]))
            self._stage("Pulling UFCStats results and fight statistics")
            cards, notice = self.feed.completed(start, through)
            self.ledger.settle(cards)
            data, imported = model.supplement(local, active.history, cards, self.feed)
            previous = set(active.state["trained_ids"])
            new = sum(b["id"] not in previous for b in model.eligible_bouts(data))
            if new == 0:
                message = notice or "Model is current. Saved forecasts scored."
                with self.lock:
                    self.job = {"status": "ready", "message": message}
                return
            state = model.fit(data, self._stage)
            model.atomic_save(self.path, {"state": state, "history": data})
            updated = model.ActiveModel(state, data)
            with self.lock:
                self.active = updated
                self.job = {
                    "status": "ready",
                    "message": f"Model updated with {new} additional training bouts.",
                    "ufcstats_bouts": imported,
                    "source_note": notice or warning,
                }
        except Exception as exc:
            logger.exception("UKAB model refresh failed")
            message = (
                str(exc)
                if isinstance(exc, (sources.FeedError, RuntimeError))
                else ("The model refresh could not finish. Check the server log and retry.")
            )
            with self.lock:
                self.job = {"status": "error", "message": message}


@lru_cache(maxsize=1)
def dashboard() -> Dashboard:
    return Dashboard(
        Path(os.getenv("UKAB_DASHBOARD_DATA", str(model.PROJECT / "artifacts/live_dashboard")))
    )


class ForecastRequest(BaseModel):
    market: bool = False


class UpdateRequest(BaseModel):
    # Requiring a JSON object keeps the local state-changing endpoint out of cross-origin forms.
    refresh: bool = True


@router.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@router.get("/api/dashboard")
def read_dashboard() -> dict[str, Any]:
    service = dashboard()
    cards, feed_error = service.schedule()
    return {
        "cards": cards,
        "feed_error": feed_error,
        "today": today().isoformat(),
        "model": service.active_model().info(),
        "feedback": service.ledger.feedback(),
        "job": service.status(),
    }


@router.get("/api/cards/{event_id}/fights/{fight_id}")
def read_fight(event_id: FeedId, fight_id: FeedId) -> dict[str, Any]:
    service = dashboard()
    _, fight = service.matchup(event_id, fight_id)
    return service.report(fight, service.ledger.latest(fight_id))


@router.get("/api/cards/{event_id}")
def read_card(event_id: FeedId) -> dict[str, Any]:
    return dashboard().card(event_id)


@router.post("/api/cards/{event_id}/fights/{fight_id}/forecast")
def run_forecast(event_id: FeedId, fight_id: FeedId, payload: ForecastRequest) -> dict[str, Any]:
    service = dashboard()
    try:
        _, fight = service.matchup(event_id, fight_id, fetch_fresh=True)
        if fight["state"] != "pre":
            raise HTTPException(409, "This matchup has already started or is off the card.")
        if fight["day"] < today().isoformat():
            raise HTTPException(409, "UFCStats is still missing a result for this past card.")
        active = service.active_model()
        trained_boundary = active.info()["calibrated_through"]
        if fight["day"] <= trained_boundary:
            raise HTTPException(409, "This matchup falls inside the active model's fitting window.")
        quote = sources.market(fight) if payload.market else None
        forecast = model.forecast(active, fight, quote)
        # Re-check status after getting the quote and generating the forecast.
        _, confirmed = service.matchup(event_id, fight_id, fetch_fresh=True)
        if confirmed["state"] != "pre":
            raise HTTPException(409, "The fight started before the forecast could be saved.")
        if [f["id"] for f in fight["fighters"]] != [f["id"] for f in confirmed["fighters"]]:
            raise HTTPException(409, "The matchup changed. Reload the card to see the new pairing.")
    except sources.FeedError as exc:
        raise HTTPException(503, str(exc)) from exc
    service.ledger.save(forecast)
    return service.report(confirmed, forecast)


@router.post("/api/model/update", status_code=202)
def update_model(payload: UpdateRequest) -> dict[str, Any]:
    if not payload.refresh:
        raise HTTPException(422, "The refresh flag must be true to update the model.")
    return dashboard().refresh()


@router.get("/api/model/update")
def update_status() -> dict[str, Any]:
    return dashboard().status()
