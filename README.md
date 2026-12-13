# UKAB

UKAB (UFC-Kalshi Algorithmic Bettor) is a local UFC fight forecasting app and
research project. Pick a fight to see fighter stats and UKAB's win probabilities.
Fetch Kalshi odds to compare the market with UKAB and see a **75% Kalshi / 25%
UKAB** probability blend. Fight cards, stats, and results come from UFCStats.

On **269 newer fights** with matched pre-card odds, the **75/25 blend picked
190 winners (70.6%)**, compared with **188 (69.9%)** for Kalshi alone. Its
probability scores were nearly identical to Kalshi's. The experimental
**50/50 log-odds blend** picked **191 winners (71.0%)**, with slightly worse
probability scores than the 75/25 blend. [See the backtest details](#backtest-details).

## Quick start

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
git clone https://github.com/rishansujesh/ukab.git
cd ukab
uv sync --locked --python 3.12
uv run uvicorn ukab.app.main:app --host 127.0.0.1 --port 8000
```

Open the [fight dashboard](http://127.0.0.1:8000/) or the
[interactive API docs](http://127.0.0.1:8000/docs). The dashboard starts with the
model and fight history included in the repository. PostgreSQL is optional for
this quick start. Live cards and quotes require network access. For UFCStats
pages that require JavaScript, UKAB can use Google Chrome on macOS or Chromium
on your `PATH`. Set `UKAB_CHROME` to use a specific browser executable.

On macOS, if XGBoost reports a missing `libomp.dylib`, install it with
`brew install libomp` and launch the server again.

### macOS app

On macOS 13 or later with the Xcode Command Line Tools and the Python environment
from the quick start, run:

```sh
./scripts/install_macos_app.sh
open "$HOME/Applications/UKAB.app"
```

The installer puts **UKAB** in your personal Applications folder. It opens in
its own window and starts the local API on port `8765` as needed. It uses this
checkout and its `.venv`. The installer picks up this checkout's `.env` when
present, or you can pass `--env-file /path/to/.env`. Run the installer again
if you move the checkout or change the env-file path. Startup logs are in
`~/Library/Logs/UKAB/backend.log`.

## Using the dashboard

1. Select a fight to see UKAB's forecast and fighter stats. The probabilities
   show how confident UKAB is in each possible winner.
2. Choose **Get Kalshi odds** to fetch two-sided winner quotes and save the
   forecast with the 75/25 blend.
3. Choose **Update model** after UFCStats posts completed fights. UKAB scores
   saved forecasts, adds eligible UFCStats results, and refits if there are new
   training bouts. It builds training features using earlier cards and fits
   calibration on forward-only predictions. The current model stays available
   while this runs.

The live model, forecasts, and source cache are stored locally under
`artifacts/live_dashboard/`. The aggregate forecast scores use the first
eligible forecast per matchup and method. Forecasts must be saved before the
card date to count in the aggregate because UFCStats supplies card dates and
the exact start time may be unverified.

## API

The local FastAPI server exposes [Swagger UI](http://127.0.0.1:8000/docs) and the
[OpenAPI schema](http://127.0.0.1:8000/openapi.json).

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/dashboard
```

| Endpoint | What it does |
| --- | --- |
| `GET /api/dashboard` | Lists cards, model metadata, saved-forecast scores, and update status |
| `GET /api/cards/{event_id}` | Lists fights on a card, including their IDs |
| `GET /api/cards/{event_id}/fights/{fight_id}` | Returns matchup details and any saved forecast or result |
| `POST /api/cards/{event_id}/fights/{fight_id}/forecast` | Generates and saves a pre-fight forecast. Send `{"market": true}` to include Kalshi and the blend |
| `POST /api/model/update` | Starts a background update with `{"refresh": true}` |
| `GET /api/model/update` | Checks update progress |
| `GET /db/health` | Checks the optional PostgreSQL connection |

The app and these commands bind to localhost for local use.

## Backtest details

### UKAB and Kalshi on the same fights

The newer test covered **304 eligible fights** from April 26 through November 21,
2026. **269 of 304 (88.5%)** had usable Kalshi quotes. The market comparison below
uses only those 269. The 75/25 model uses a weighted average of probabilities.
The 50/50 model averages Kalshi and tuned UKAB in log-odds space.

| Forecast | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **75% Kalshi / 25% archived UKAB** | **190/269** | **70.6%** | 0.20837 | 0.60650 | 0.73642 |
| **50/50 Kalshi and tuned UKAB in log-odds** | **191/269** | **71.0%** | 0.21207 | 0.61453 | 0.72746 |
| Kalshi alone | 188/269 | 69.9% | 0.20801 | 0.60624 | 0.73634 |
| Archived UKAB alone | 164/269 | 61.0% | 0.23146 | 0.65985 | 0.66985 |

**Accuracy** is the share of winners picked correctly. **Brier score** is the
average squared error of the probabilities. **Log loss** penalizes confident
misses particularly heavily. Lower is better for both. **AUC** measures how
well the probabilities rank winning outcomes above losing ones. Higher is
better.

On a separate 277-fight historical sample, the original 75/25 blend picked
**189 winners vs. 184** for Kalshi and lowered log loss from **0.60842 to
0.60585**. Using UKAB's heuristic composites in that blend picked **190 vs.
184** on the same sample. On the newer sample, the 75/25 blend's paired 95%
intervals included zero for differences in accuracy, Brier, and log loss.
A repeatable market edge remains unproven.

### Standalone models on all 304 newer fights

| UKAB model | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived XGBoost with sigmoid calibration | 182/304 | 59.9% | 0.23589 | 0.67019 | 0.65556 |
| Archived XGBoost, raw probabilities | 182/304 | 59.9% | 0.23205 | 0.65705 | 0.65556 |
| Average of tuned standalone and tuned composites | 189/304 | 62.2% | 0.23541 | 0.66693 | 0.65621 |
| Tuned XGBoost with heuristic composites | 192/304 | 63.2% | 0.23872 | 0.67571 | 0.65252 |

### How the evaluation worked

- The follow-up compared **564 XGBoost configurations** across fighter-only,
  odds-input, and market-correction models. It used rolling, whole-card splits
  for model selection and reserved the 304 newer outcomes for scoring. Model
  fitting, calibration, and fighter histories for the newer test were capped
  on April 25, 2026.
- The market benchmark used the last valid two-sided Kalshi quotes in the
  30-minute window ending two hours before each scheduled card start. Of the
  35 unmatched fights, 30 had missing markets, two had ambiguous matches,
  and three lacked a schedule match.
- A separate historical replay let completed cards update fighter history
  before later cards. This improved UKAB from **366/571 (64.1%) to 378/571
  (66.2%)** with fixed model weights. The live app can also refit on demand.
- The newer cohort had already been examined in previous rounds. These results
  describe a retrospective comparison, with uncertainty estimated by paired
  resampling of whole event dates.

See the [research and reproduction guide](docs/RESEARCH_RESULTS.md),
[full tuning report and model settings](artifacts/research/ukab_autoresearch_v1/README.md),
and [per-fight predictions and quote coverage](artifacts/research/ukab_autoresearch_v1/evidence).
The [original model audit](docs/MODEL_AUDIT.md) documents the earlier training
and evaluation splits.

## Development and data ingestion

For PostgreSQL-backed UFCStats ingestion and research workflows, install Docker
with Docker Compose and run:

```sh
cp .env.example .env
docker compose up -d postgres
uv run alembic upgrade head
uv run python -m ukab.app.core.db_smoke
```

The development database listens on host port `5433`. The
[historical ingestion and evaluation workflow](docs/PHASE4D.md) covers the
original training pipeline. To fetch and inspect the UFCStats index and a few
raw event pages:

```sh
uv run python -m ukab.app.cli.fetch_raw --url 'http://ufcstats.com/statistics/events/completed?page=all'
uv run python -m ukab.app.cli.list_events
uv run python -m ukab.app.cli.fetch_events --limit 5
```

Run the tests and verify the research artifacts from the repository root:

```sh
uv run pytest -q
python3 scripts/verify_research_archive.py
```
