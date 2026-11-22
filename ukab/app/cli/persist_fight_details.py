from __future__ import annotations

import argparse
import sys
from typing import Any, cast

from ukab.app.services.ufcstats_persist_fight import persist_fight_details


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persist one UFCStats fight-details page.")
    parser.add_argument("--fight-url", required=True, help="UFCStats fight-details URL")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    try:
        result = persist_fight_details(args.fight_url)
    except Exception as exc:
        print(f"PERSIST_FIGHT_ERROR {exc}", file=sys.stderr)
        return 1

    fighters = cast(list[str], result.get("fighters", []))
    fighter_pair = "|".join(fighters) if fighters else ""
    print("PERSIST_FIGHT_OK")
    print(f"bout_id={cast(Any, result.get('bout_id'))}")
    print(f"fighters={fighter_pair}")
    print(f"totals={cast(Any, result.get('totals'))}")
    print(f"rounds={cast(Any, result.get('rounds'))}")
    print(f"by_target={cast(Any, result.get('by_target'))}")
    print(f"by_position={cast(Any, result.get('by_position'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
