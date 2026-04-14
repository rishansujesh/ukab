db-up:
	docker compose up -d

db-down:
	docker compose down

db-logs:
	docker compose logs -f --tail=100 postgres

db-smoke:
	uv run python -m ukab.app.core.db_smoke
