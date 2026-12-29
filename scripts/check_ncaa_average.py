"""Does the source's average NCAA price know the result? Compares it with the median bookmaker price.

A genuine pregame average should win about as often as the bookmaker median implies, whichever way it leans.
Run from the project root: python scripts/check_ncaa_average.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sports_ai import config as C  # noqa: E402

raw = C.RAW / "kaggle_us"
games = pd.read_parquet(raw / "games.parquet").drop_duplicates("game_id")
games = games[games["competition"] == "NCAA Men"].set_index("game_id")
odds = pd.read_parquet(raw / "closing_odds.parquet")
odds = odds[(odds["market"] == "moneyline") & odds["game_id"].isin(games.index)
            & (odds["home_odds"] > 1) & (odds["away_odds"] > 1)].copy()
odds["q"] = (1 / odds["home_odds"]) / (1 / odds["home_odds"] + 1 / odds["away_odds"])
books = odds.groupby("game_id")["q"].agg(["median", "size"])
books = books[books["size"] >= 5]

d = games.loc[books.index].copy()
d["median"] = books["median"]
d["average"] = (1 / d["avg_home_odds"]) / (1 / d["avg_home_odds"] + 1 / d["avg_away_odds"])
d = d[d["average"].notna()]
date = pd.to_datetime(d["date"])
d["season_ending"] = date.dt.year + (date.dt.month >= 7)
home_won = (d["home_score"] > d["away_score"]).astype(float)
lean = d["average"] - d["median"]
d["won"] = np.where(lean > 0, home_won, 1 - home_won)
d["expected"] = np.where(lean > 0, d["median"], 1 - d["median"])

rows = []
for minimum in (0.005, 0.01, 0.02):
    for season, x in d[lean.abs() > minimum].groupby("season_ending"):
        if len(x) >= 20:
            spread = np.sqrt((x["expected"] * (1 - x["expected"])).sum())
            rows.append(dict(minimum_lean=minimum, season_ending=season, games=len(x), won=x["won"].mean(),
                             expected=x["expected"].mean(), z=(x["won"] - x["expected"]).sum() / spread))
out = pd.DataFrame(rows).round(4)
out.to_csv(C.RESULTS / C.EXPERIMENT / "ncaa_average_check.csv", index=False)
print(out.to_string(index=False))
