# UKAB Scaffold

UKAB (UFC-Kalshi Algorithmic Bettor) is a local end-to-end system that ingests UFC data, builds leakage-safe pre-fight fighter snapshots, estimates calibrated win probabilities with uncertainty, compares those probabilities against Kalshi market prices for edge after costs, and supports human-approved, risk-controlled execution with full logging.

## Python Version

This scaffold is pinned to Python **3.12**.

## Project Layout

```text
ukab/
  app/
    __init__.py
    core/
      __init__.py
  tests/
    __init__.py
    test_smoke.py
```

## Setup (uv)

```bash
# from the repository root
uv sync --python 3.12
```

## Development Commands

```bash
# format
uv run ruff format ukab

# lint
uv run ruff check ukab

# type check
uv run mypy ukab

# tests
uv run pytest
```

## Run API

```bash
uv run uvicorn ukab.app.main:app --reload --port 8000
```

## Test (quiet)

```bash
uv run pytest -q
```

Note: local Docker Postgres is mapped to host port `5433`; set that in your `.env` `DATABASE_URL`.

## LibreSpeed Deployment

LibreSpeed is hosted separately on a GCP VM in backend mode, not inside this main app runtime.
The React frontend will call that VM for speed tests, while Flask remains the system of record for submissions.
Deployment files are in `deployment/librespeed/`.
