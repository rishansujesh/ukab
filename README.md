# UKAB

UKAB (UFC-Kalshi Algorithmic Bettor) is a local backend for UFC data ingestion and modeling.
Implemented scope includes UFCStats ingestion and historical backfill, PostgreSQL
and Alembic, historical pre-fight snapshots, neutral matchup features, logistic
and XGBoost baselines, probability calibration, ensemble disagreement, and
chronological evaluation tooling.

## Backtest highlights

The **75% Kalshi / 25% original UKAB probability blend** offered the best balance
of winner picks and probability quality. On 269 newer fights with pre-card
Kalshi quotes, it picked **190 winners (70.6%)**, two more than Kalshi alone,
with nearly the same log loss. The **50/50 log-odds blend** had the highest
winner-pick accuracy at **191/269 (71.0%)**, with slightly higher Brier and log loss.

| Forecast on the same 269 fights | Correct | Brier ↓ | Log loss ↓ |
| --- | ---: | ---: | ---: |
| **75% Kalshi / 25% original UKAB** | **190** | 0.20837 | 0.60650 |
| **50/50 Kalshi and tuned UKAB in log-odds** | **191** | 0.21207 | 0.61453 |
| Kalshi alone | 188 | **0.20801** | **0.60624** |

On a separate 277-fight historical sample, the original 75/25 blend picked
**189 vs. 184** for Kalshi and lowered log loss from **0.60842 to 0.60585**
in aggregate. Using UKAB's heuristic composites in that blend picked **190 vs.
184** on those same older fights.

The follow-up ran **564 XGBoost configurations** across fighter-only, odds-input,
and market-correction models. The newer outcomes were reserved for scoring.
These retrospective comparisons leave a repeatable market advantage open.
See the [research and reproduction guide](docs/RESEARCH_RESULTS.md) and
[full autoresearch results](artifacts/research/ukab_autoresearch_v1/README.md).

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

Open [the fight dashboard](http://127.0.0.1:8000/) to choose a UFCStats card,
inspect a matchup, and compare the archived UKAB model with the 75% Kalshi /
25% UKAB blend. **Get Kalshi odds** fetches the current matching two-sided
winner quotes and saves the resulting forecast. UFCStats supplies the cards,
fighter history, results, and training rows. The app caches verified pages and
uses local Chrome to render UFCStats when the site requires JavaScript.

**Update model** checks for completed UFCStats cards and scores saved forecasts
against settled results. The refit keeps the archived model's XGBoost settings,
builds each training row from strictly earlier cards, and fits probability
calibration on forward-only predictions. The refreshed tree is then fitted on
all eligible completed bouts. The previous model stays available while the job
runs. The active dashboard model and forecast ledger are saved locally under
`artifacts/live_dashboard/`.

UFCStats lists card dates. Same-day snapshots can have an unverified start
time, so only forecasts saved before the card date count in the aggregate
forecast scores. The aggregate uses the first eligible forecast per matchup
for each method. The matchup view shows the latest saved prediction, its
confidence, and the actual outcome when available. The dashboard shows its
latest verified fighter-history date.

Health checks:

- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/db/health`

## Install UKAB for macOS

On macOS 13 or later, with the Xcode Command Line Tools and the project's Python
environment available, run from the repository:

```bash
./scripts/install_macos_app.sh
open "$HOME/Applications/UKAB.app"
```

The installer creates `UKAB.app` in your personal Applications folder. The app
opens the dashboard in its own window and starts a local server on port `8765`
as needed. It uses this checkout and its `.venv`, and loads the checkout's `.env`
if present. Pass `--env-file /path/to/.env` to use an existing file elsewhere.
Run the installer again if you move the repository or change the env-file path.
Startup errors link to `~/Library/Logs/UKAB/backend.log`.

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
