# UKAB

UKAB (UFC-Kalshi Algorithmic Bettor) is a local backend for UFC data ingestion and modeling.
Implemented scope includes UFCStats ingestion and historical backfill, PostgreSQL
and Alembic, historical pre-fight snapshots, neutral matchup features, logistic
and XGBoost baselines, probability calibration, ensemble disagreement, and
chronological evaluation tooling.

See the [research results and reproduction guide](docs/RESEARCH_RESULTS.md) for
the frozen backtests, historical feedback experiments, market benchmark, and
market blend study. The 75% Kalshi / 25% UKAB blend picked 189 of 277 winners
versus 184 for Kalshi alone. It added one correct pick in the later 2026 slice,
but the aggregate log-loss improvement did not repeat there. Market analysis is
offline, and there is no demonstrated trading edge.

The [Phase 4D workflow](docs/PHASE4D.md) and [original model audit](docs/MODEL_AUDIT.md)
document the underlying implementation and historical limitations.

## Requirements

- Python `3.12`
- `uv`
- Docker + Docker Compose

## Setup

1. Install dependencies:

```bash
uv sync --python 3.12
```

2. Create your env file:

```bash
cp .env.example .env
```

3. Start Postgres (mapped to host `5433`):

```bash
docker compose up -d postgres
```

or:

```bash
make db-up
```

4. Run migrations:

```bash
uv run alembic upgrade head
```

or:

```bash
make db-upgrade
```

## Run The API

```bash
uv run uvicorn ukab.app.main:app --reload --port 8000
```

Health checks:

- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/db/health`

## UFCStats Ingestion Commands

Fetch and store the UFCStats completed-events index page:

```bash
uv run python -m ukab.app.cli.fetch_raw --url "http://ufcstats.com/statistics/events/completed?page=all"
```

List parsed event URLs from latest stored completed-events page:

```bash
uv run python -m ukab.app.cli.list_events
```

Fetch and store raw event detail pages (default source: latest completed-events index):

```bash
uv run python -m ukab.app.cli.fetch_events --limit 5
```

## Useful Database Commands

```bash
make db-up
make db-logs
make db-current
make db-history
make db-downgrade
make db-down
```

## Dev/Test Commands

```bash
uv run ruff format ukab
uv run ruff check ukab
uv run mypy ukab
uv run pytest
uv run pytest -q
```
