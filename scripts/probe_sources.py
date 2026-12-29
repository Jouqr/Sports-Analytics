"""Probe optional sources and report priced coverage by half-year."""
import re
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 40)


def probe(label, url, **kwargs):
    try:
        r = requests.get(url, timeout=60, **kwargs)
        print(f"{label}: {r.status_code} final={r.url} bytes={len(r.content)}")
        return r if r.ok else None
    except requests.RequestException as exc:
        print(f"{label}: FAILED {exc}")
        return None


page = probe("tennis index", "https://www.tennis-data.co.uk/alldata.php")
if page:
    print(re.findall(r'(?i)href="?([^" >]+\.(?:xlsx?|zip|csv))', page.text)[:70])

nhl = probe(
    "nhl games",
    "https://api.nhle.com/stats/rest/en/game",
    params={"cayenneExp": "season=20252026 and gameType=2", "limit": -1},
)
if nhl:
    data = nhl.json()["data"]
    print(len(data), data[0])
summary = probe(
    "nhl team summary",
    "https://api.nhle.com/stats/rest/en/team/summary",
    params={"isGame": "true", "limit": 5, "cayenneExp": "seasonId=20252026 and gameTypeId=2"},
)
if summary:
    print(summary.json()["data"][:1])

g = pd.read_parquet(RAW / "kaggle_us" / "games.parquet")
g["date"] = pd.to_datetime(g["date"])
g["half"] = g["date"].dt.year.astype(str) + "H" + ((g["date"].dt.month > 6) + 1).astype(str)
priced = g[g["avg_home_odds"].notna() & g["avg_away_odds"].notna()]
print(priced.groupby(["half", "competition"]).size().unstack().to_string())
print(g.groupby("competition")["date"].agg(["min", "max"]))
print("missing scores", g["home_score"].isna().sum())
print("duplicates", g.duplicated(["competition", "date", "home_team", "away_team"]).sum())
print("tied scores", g[g["home_score"] == g["away_score"]].groupby("competition").size().to_dict())
print(sorted(g[(g["competition"] == "NHL") & (g["date"] >= "2015-01-01")]["home_team"].unique()))

odds = pd.read_parquet(RAW / "kaggle_us" / "closing_odds.parquet").merge(
    g[["game_id", "competition", "season"]], on="game_id", how="left"
)
print(odds.groupby(["competition", "season"]).agg(rows=("game_id", "size"), games=("game_id", "nunique")).to_string())
print("overround quantiles", (1 / priced["avg_home_odds"] + 1 / priced["avg_away_odds"] + (1 / priced["avg_draw_odds"]).fillna(0)).groupby(priced["competition"]).describe().to_string())

n = pd.read_csv(RAW / "nfl_games.csv")
print(n.groupby("season")[["home_score", "home_moneyline", "home_spread_odds", "over_odds"]].count().tail(24).to_string())
