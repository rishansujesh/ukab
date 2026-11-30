"""Collect public pre-card Kalshi bid/ask quotes for UFC target pairs."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

API = "https://external-api.kalshi.com/trade-api/v2"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
SERIES = "KXUFCFIGHT"
UTC = timezone.utc
DAY = timedelta(days=1)
FIELDS = (
    "id day a b reason market_p_a bid_a ask_a bid_b ask_b quote_utc "
    "cutoff_utc espn_event espn_id espn_start_utc kalshi_event ticker_a "
    "ticker_b"
).split()

# Aliases only for spelling/transliteration differences verified by card and opponent.
ALIASES = {
    "abusupiyanmagomedov": "abusmagomedov",
    "alexvolkanovski": "alexandervolkanovski",
    "allenrockyfrye": "allenfryejr",
    "bernardosopaj": "benardosopaj",
    "billygoff": "billyraygoff",
    "cameronrowston": "camrowston",
    "carloslealmiranda": "carlosleal",
    "christianduncan": "christianleroyduncan",
    "christianquinonez": "cristianquinonez",
    "christopherpadilla": "chrispadilla",
    "danielgustavosantos": "danielsantos",
    "danielhooker": "danhooker",
    "gabrielgreen": "gabegreen",
    "geoffreyneal": "geoffneal",
    "georgetucotokkos": "tucotokkos",
    "imanolrodriguezpillado": "imanolrodriguez",
    "jakubwikacz": "jakubwiklacz",
    "jesussantosaguilar": "jesusaguilar",
    "jimcrute": "jimmycrute",
    "josemariscal": "chepemariscal",
    "josemigueldelgado": "josedelgado",
    "khalilrountree": "khalilrountreejr",
    "landonvannata": "landovannata",
    "luanluizlacerda": "luanlacerda",
    "michaelaswell": "michaelaswelljr",
    "muhammadjonnaimov": "muhammadnaimov",
    "myktybekorolbayuulu": "myktybekorolbai",
    "paulohenriquecosta": "paulocosta",
    "raffaelcerqueira": "rafaelcerqueira",
    "robertruchaa": "robertruchala",
    "sergeyspivak": "sergheispivac",
    "sharabutdinmagomedov": "sharamagomedov",
    "soyoungyou": "suyoungyou",
    "tycolemiller": "tymiller",
    "viniciusdeoliveira": "viniciusoliveira",
    "wesleyschultz": "wesschultz",
}


def norm(s):
    s = "".join(
        ch for ch in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(ch)
    )
    name = re.sub(r"[^a-z0-9]", "", s)
    return ALIASES.get(name, name)


def pair(a, b):
    return frozenset((norm(a), norm(b)))


def utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Expected a timestamp with an offset")
    return parsed.astimezone(UTC)


def midnight(day):
    return datetime.combine(day, datetime.min.time(), UTC)


def schedule(payload):
    rows = []
    for event in payload["events"]:
        times = [utc(event["date"])]
        pairs = []
        for competition in event.get("competitions", []):
            if competition.get("date"):
                times.append(utc(competition["date"]))
            names = [
                c.get("athlete", {}).get("displayName") for c in competition.get("competitors", [])
            ]
            if len(names) == 2 and all(names):
                pairs.append(names)
        rows.append(
            dict(
                id=str(event["id"]),
                name=event["name"],
                day=times[0].date().isoformat(),
                start=min(times).isoformat(),
                pairs=pairs,
            )
        )
    return rows


def markets(payload):
    fields = ("event_ticker", "ticker", "yes_sub_title", "close_time")
    return [{key: row.get(key) for key in fields} for row in payload["markets"]]


def close_price(side):
    if not isinstance(side, dict):
        return None
    try:
        dollars = side.get("close_dollars", side.get("close"))
        # Historical and current endpoints both send fixed-point dollar strings.
        # Historical payloads may also contain legacy integer cents.
        price = float(dollars)
        if "close_dollars" not in side and type(dollars) is int:
            price /= 100
        return price if math.isfinite(price) else None
    except (TypeError, ValueError, KeyError, OverflowError):
        return None


def candle_rows(payload):
    return [
        {
            "ts": row.get("end_period_ts"),
            "bid": close_price(row.get("yes_bid")),
            "ask": close_price(row.get("yes_ask")),
        }
        for row in payload["candlesticks"]
    ]


class FetchError(RuntimeError):
    pass


class PublicData:
    def __init__(self, cache):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.last_request = 0

    def get(self, url, params):
        for attempt in range(3):
            time.sleep(max(0, 0.125 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                with urlopen(url + "?" + urlencode(params), timeout=15) as response:
                    return json.load(response)
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise FetchError(f"HTTP {exc.code} from {url}") from exc
                retry = exc.headers.get("Retry-After", "")
                delay = (
                    int(retry) if retry.isascii() and retry.isdecimal() and len(retry) < 8 else 0
                )
            except (URLError, OSError, ValueError) as exc:
                if attempt == 2:
                    raise FetchError(f"Request failed for {url}: {exc}") from exc
                delay = 0
            time.sleep(min(8, max(delay, 2**attempt)))

    def cached(self, url, params, project, ttl):
        identity = json.dumps([2 if project is candle_rows else 1, url, params], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        path = self.cache / (key + ".json")
        try:
            if time.time() - path.stat().st_mtime < ttl:
                return json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            pass
        try:
            data = project(self.get(url, params))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise FetchError(f"Invalid response from {url}: {exc}") from exc
        with tempfile.NamedTemporaryFile(mode="w", dir=self.cache, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(data, handle, allow_nan=False)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return data

    def schedules(self, first, last):
        params = {"dates": f"{first:%Y%m%d}-{last:%Y%m%d}", "limit": 100}
        rows = self.cached(ESPN, params, schedule, 3600)
        if len(rows) >= params["limit"]:
            if first == last:
                raise FetchError("ESPN schedule returned the event limit for one day")
            middle = first + (last - first) // 2
            return self.schedules(first, middle) + self.schedules(middle + DAY, last)
        return rows

    def market_pages(self, historical, first, last):
        path = "/historical/markets" if historical else "/markets"
        params = dict(
            series_ticker=SERIES,
            limit=500,
            min_close_ts=int(midnight(first).timestamp()),
            max_close_ts=int(midnight(last + DAY).timestamp()),
        )
        # Some deployments restrict close-time filters to closed live markets.
        if not historical:
            params = dict(series_ticker=SERIES, limit=500)

        def project(payload):
            cursor = payload.get("cursor") or ""
            if not isinstance(cursor, str):
                raise ValueError("Invalid market cursor")
            return dict(rows=markets(payload), cursor=cursor)

        seen = set()
        rows = []
        for _ in range(25):
            page = self.cached(API + path, params, project, 3600)
            rows.extend(page["rows"])
            cursor = page["cursor"]
            if not cursor:
                return rows
            if cursor in seen:
                raise FetchError(f"Repeated cursor from {path}")
            seen.add(cursor)
            params["cursor"] = cursor
        raise FetchError(f"Pagination limit reached for {path}")

    def candles(self, ticker, cutoff, sources):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", ticker):
            raise FetchError("Invalid market ticker")
        params = dict(start_ts=cutoff - 1800, end_ts=cutoff, period_interval=1)
        paths = (
            f"/historical/markets/{ticker}/candlesticks",
            f"/series/{SERIES}/markets/{ticker}/candlesticks",
        )
        available = False
        failures = []
        for historical in (
            *sorted(sources, reverse=True),
            *sorted({True, False} - sources, reverse=True),
        ):
            try:
                rows = self.cached(API + paths[0 if historical else 1], params, candle_rows, 3600)
            except FetchError as exc:
                failures.append(str(exc))
                continue
            if rows:
                return rows
            available = True
        if available:
            return []
        raise FetchError(" / ".join(failures))


def best_quotes(candles_a, candles_b, cutoff):
    sides = []
    for series in (candles_a, candles_b):
        side = {}
        conflicts = set()
        for row in series:
            ts, bid, ask = row["ts"], row["bid"], row["ask"]
            if type(ts) is not int or not cutoff - 1800 < ts <= cutoff:
                continue
            if bid is None or ask is None or not 0 < bid <= ask < 1:
                continue
            prices = bid, ask
            if ts in side and side[ts] != prices:
                conflicts.add(ts)
            side[ts] = prices
        for ts in conflicts:
            del side[ts]
        sides.append(side)
    first, second = sides
    common = first.keys() & second.keys()
    if common:
        ts = max(common)
        return ts, *first[ts], *second[ts]


def report_error(exc):
    print(exc, file=sys.stderr)


def collect(targets, data):
    by_month = defaultdict(list)
    for row in targets:
        by_month[row["_date"].replace(day=1)].append(row)

    live = []
    live_failed = False
    if by_month:
        try:
            live = data.market_pages(False, min(by_month), max(by_month))
        except FetchError as exc:
            report_error(exc)
            live_failed = True

    for batch in by_month.values():
        first = min(row["_date"] for row in batch)
        last = max(row["_date"] for row in batch)
        try:
            events = data.schedules(first - 2 * DAY, last + 2 * DAY)
        except FetchError as exc:
            report_error(exc)
            for row in batch:
                row["reason"] = "ESPN schedule unavailable"
            continue

        archive_failed = False
        try:
            archive = data.market_pages(True, first - 3 * DAY, last + 4 * DAY)
        except FetchError as exc:
            report_error(exc)
            archive = []
            archive_failed = True

        by_event = defaultdict(dict)
        sources = defaultdict(set)
        conflicts = set()
        for historical, rows in ((False, live), (True, archive)):
            for market in rows:
                event, ticker = market["event_ticker"], market["ticker"]
                if not isinstance(event, str) or not event.startswith(SERIES + "-"):
                    continue
                if not isinstance(ticker, str) or not ticker.startswith(event + "-"):
                    conflicts.add(event)
                    continue
                previous = by_event[event].get(ticker)
                if previous is not None and market != previous:
                    conflicts.add(event)
                by_event[event][ticker] = market
                sources[ticker].add(historical)

        by_pair = defaultdict(list)
        for event, listings in by_event.items():
            if event in conflicts or len(listings) != 2:
                continue
            sides = list(listings.values())
            names = [m["yes_sub_title"] for m in sides]
            if not all(isinstance(name, str) and norm(name) for name in names):
                continue
            try:
                close = min(utc(m["close_time"]) for m in sides)
            except (AttributeError, TypeError, ValueError):
                continue
            by_pair[pair(*names)].append((event, sides, close))

        for row in batch:
            enrich(row, events, by_pair, sources, data, live_failed, archive_failed)


def enrich(row, events, by_pair, sources, data, live_failed, archive_failed):
    names = pair(row["a"], row["b"])
    scheduled = {}
    day = row["_date"]
    for event in events:
        start = utc(event["start"])
        listed_day = date.fromisoformat(event["day"])
        if min(abs((day - start.date()).days), abs((day - listed_day).days)) > 1:
            continue
        if not any(pair(*opponents) == names for opponents in event["pairs"]):
            continue
        previous = scheduled.get(event["id"])
        if previous is None or start < utc(previous["start"]):
            scheduled[event["id"]] = event

    if len(scheduled) != 1:
        row["reason"] = "Ambiguous ESPN schedule" if scheduled else "No ESPN schedule match"
        return

    event = next(iter(scheduled.values()))
    start = utc(event["start"])
    cutoff = start - timedelta(hours=2)
    row.update(
        espn_event=event["name"],
        espn_id=event["id"],
        espn_start_utc=start.isoformat(),
        cutoff_utc=cutoff.isoformat(),
    )
    fits = [
        (key, sides)
        for key, sides, close in by_pair.get(names, [])
        if cutoff < close < start + timedelta(hours=30)
    ]
    if len(fits) != 1:
        if fits:
            row["reason"] = "Ambiguous Kalshi winner market"
        elif live_failed or archive_failed:
            row["reason"] = "Kalshi market discovery incomplete"
        else:
            row["reason"] = "No Kalshi winner market match"
        return

    key, sides = fits[0]
    tickers = {norm(m["yes_sub_title"]): m["ticker"] for m in sides}
    a, b = (tickers[norm(row[side])] for side in ("a", "b"))
    row.update(kalshi_event=key, ticker_a=a, ticker_b=b)
    if live_failed or archive_failed:
        row["reason"] = "Kalshi market discovery incomplete"
        return
    ts = int(cutoff.timestamp())
    try:
        quote = best_quotes(data.candles(a, ts, sources[a]), data.candles(b, ts, sources[b]), ts)
    except FetchError as exc:
        report_error(exc)
        row["reason"] = "Quote endpoint unavailable"
        return
    if quote is None:
        row["reason"] = "No synchronized two-sided pre-card quote"
        return
    quote_ts, bid_a, ask_a, bid_b, ask_b = quote
    row.update(
        reason="Scored",
        quote_utc=datetime.fromtimestamp(quote_ts, UTC).isoformat(),
        bid_a=bid_a,
        ask_a=ask_a,
        bid_b=bid_b,
        ask_b=ask_b,
        market_p_a=(bid_a + ask_a) / (bid_a + ask_a + bid_b + ask_b),
    )


def read_targets(path):
    targets = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = ("id", "day", "a", "b")
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError("Target CSV must have id, day, a, b columns")
        for raw in reader:
            row = {field: raw[field] or "" for field in required}
            try:
                row["_date"] = date.fromisoformat(row["day"])
                names = pair(row["a"], row["b"])
                if not row["id"].strip() or len(names) != 2 or "" in names:
                    raise ValueError
            except ValueError:
                row["reason"] = "Invalid target"
            targets.append(row)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "out", "cache"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.targets.resolve() == args.out.resolve():
        parser.error("--out must differ from --targets")
    try:
        targets = read_targets(args.targets)
        collect([row for row in targets if "reason" not in row], PublicData(args.cache))
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(targets)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    for reason, count in sorted(Counter(row["reason"] for row in targets).items()):
        print(f"{count:6}  {reason}", file=sys.stderr)


if __name__ == "__main__":
    main()
