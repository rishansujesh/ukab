from __future__ import annotations

import argparse
import hashlib
import sys

from ukab.app.services.ufcstats_raw_fetch import fetch_and_store_with_result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and persist one raw UFCStats page.")
    parser.add_argument("--url", required=True, help="URL to fetch and store in raw_pages")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    try:
        result = fetch_and_store_with_result(args.url)
    except Exception as exc:
        print(f"RAW_FETCH_ERROR {exc}", file=sys.stderr)
        return 1

    sha256_prefix = hashlib.sha256(result["text"].encode("utf-8")).hexdigest()[:12]
    print(f"RAW_FETCH_OK {result['status_code']} {sha256_prefix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
