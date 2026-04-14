from __future__ import annotations

import sys

from ukab.app.core.db import db_select_one


def main() -> int:
    try:
        db_select_one()
    except Exception as exc:
        print(f"DB smoke failed: {exc}", file=sys.stderr)
        return 1

    print("DB_SMOKE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
