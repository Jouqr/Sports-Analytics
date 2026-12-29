"""Free public downloads with on-disk caching and minimum refresh intervals."""
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from . import config as C

REFRESH_SECONDS = 6 * 3600
SOCCER_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
NFL_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/archangel0x01/nba-nhl-and-college-basketball-results-and-odds"
TENNIS_INDEX = "https://www.tennis-data.co.uk/data.php"
NHL_TEAMS = (
    "ANA ARI BOS BUF CAR CBJ CGY CHI COL DAL DET EDM FLA LAK MIN MTL NJD NSH NYI NYR "
    "OTT PHI PHX PIT SEA SJS STL TBL TOR UTA VAN VGK WPG WSH"
).split()


def fetch(url, path, refresh=False, timeout=90):
    """Download url to path. Returns 'cached', 'downloaded' or 'missing'."""
    if path.exists():
        if not refresh or time.time() - path.stat().st_mtime < REFRESH_SECONDS:
            return "cached"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=timeout)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return "missing"
        if r.status_code in (429, 500, 502, 503) and attempt < 2:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        if "Last-Modified" in r.headers:
            path.with_suffix(path.suffix + ".meta").write_text(r.headers["Last-Modified"])
        return "downloaded"


def current_season_start(now=None):
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1


def soccer_file(start, league):
    return C.RAW / "soccer" / f"{league}_{start}.csv"


def soccer(live_only=False):
    current = current_season_start()
    first = current if live_only else C.SOCCER_FIRST_SEASON
    jobs = []
    for start in range(first, current + 1):
        code = f"{start % 100:02d}{(start + 1) % 100:02d}"
        for league in C.SOCCER_LEAGUES:
            jobs.append((SOCCER_URL.format(season=code, league=league), soccer_file(start, league), start == current))
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda j: fetch(*j), jobs))


def fixtures():
    return fetch(FIXTURES_URL, C.RAW / "fixtures.csv", refresh=True)


def nfl():
    return fetch(NFL_URL, C.RAW / "nfl_games.csv", refresh=True)


def us():
    folder = C.RAW / "kaggle_us"
    if (folder / "games.parquet").exists() and (folder / "closing_odds.parquet").exists():
        return "cached"
    r = requests.get(KAGGLE_URL, timeout=300)
    r.raise_for_status()
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in ("games.parquet", "closing_odds.parquet", "data_dictionary.csv"):
            (folder / name).write_bytes(z.read(name))
    return "downloaded"


def tennis():
    index = requests.get(TENNIS_INDEX, timeout=60)
    index.raise_for_status()
    base = index.url.rsplit("/", 1)[0]
    links = set(re.findall(r'(?i)href="?([^" >]+/(\d{4})(w?)/\d{4}\.(xlsx?))', index.text))
    this_year = datetime.now(timezone.utc).year
    out = []
    for href, year, women, ext in sorted(links):
        if int(year) < C.TENNIS_FIRST_YEAR:
            continue
        path = C.RAW / "tennis" / f"{'wta' if women else 'atp'}_{year}.{ext.lower()}"
        out.append(fetch(f"{base}/{href.lstrip('/')}", path, refresh=int(year) == this_year))
    return out


def nhl_results():
    """Cache which NHL games were decided in regulation, by season."""
    folder = C.RAW / "nhl"
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for start in range(C.NHL_FIRST_SEASON, 2026):
        path = folder / f"{start}.json"
        if path.exists():
            out.append("cached")
            continue

        def team(code, start=start):
            r = requests.get(
                f"https://api-web.nhle.com/v1/club-schedule-season/{code}/{start}{start + 1}", timeout=60
            )
            time.sleep(0.2)
            return r.json().get("games", []) if r.ok else []

        games = {}
        with ThreadPoolExecutor(3) as pool:
            for rows in pool.map(team, NHL_TEAMS):
                for g in rows:
                    outcome = g.get("gameOutcome", {}).get("lastPeriodType")
                    if outcome and g.get("gameType") in (2, 3):
                        games[g["id"]] = [
                            g["gameDate"], g["homeTeam"]["abbrev"], g["awayTeam"]["abbrev"],
                            g["homeTeam"]["score"], g["awayTeam"]["score"], outcome,
                        ]
        if len(games) < 500:
            raise RuntimeError(f"NHL {start}: only {len(games)} games returned")
        path.write_text(json.dumps(list(games.values())))
        out.append("downloaded")
    return out


def everything():
    for name, job in (("soccer", soccer), ("fixtures", fixtures), ("nfl", nfl), ("us", us),
                      ("tennis", tennis), ("nhl", nhl_results)):
        started = time.time()
        res = job()
        res = [res] if isinstance(res, str) else res
        counts = {k: res.count(k) for k in sorted(set(res))}
        print(f"{name}: {counts} in {time.time() - started:.0f}s", flush=True)
