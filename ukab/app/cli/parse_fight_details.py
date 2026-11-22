from __future__ import annotations

import argparse
import json
import sys
from typing import cast

from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_fight import parse_fight_details


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse a stored UFCStats fight-details page.")
    parser.add_argument("--fight-url", required=True, help="UFCStats fight-details URL")
    return parser.parse_args()


def _print_rows(label: str, rows: list[dict[str, object]], limit: int) -> None:
    print(f"{label} {len(rows)}")
    for row in rows[:limit]:
        print(json.dumps(row, sort_keys=True))


def main() -> int:
    args = _parse_args()

    try:
        content_text, _content_type = get_latest_raw_page(source="ufcstats", url=args.fight_url)
        parsed = parse_fight_details(content_text)
    except Exception as exc:
        print(f"PARSE_FIGHT_DETAILS_ERROR {exc}", file=sys.stderr)
        return 1

    fighters = cast(list[str], parsed.get("fighters", []))
    totals = cast(list[dict[str, object]], parsed.get("totals", []))
    rounds = cast(list[dict[str, object]], parsed.get("rounds", []))
    by_target_round = cast(list[dict[str, object]], parsed.get("by_target_round", []))
    by_position_round = cast(list[dict[str, object]], parsed.get("by_position_round", []))

    print(f"FIGHTERS {fighters}")
    _print_rows("TOTALS_COUNT", totals, 2)
    _print_rows("ROUNDS_COUNT", rounds, 4)
    print(f"BY_TARGET_ROUND_COUNT {len(by_target_round)}")
    print(f"BY_POSITION_ROUND_COUNT {len(by_position_round)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
