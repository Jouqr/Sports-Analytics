"""Normalise every source into events plus one row per possible selection."""
import json
import unicodedata
import warnings

import numpy as np
import pandas as pd

from . import config as C

EVENT_COLS = ["eid", "league", "date", "kickoff", "home", "away", "hs", "as_", "extra"]
NAMED_BOOKS = ("B365", "BW", "IW", "LB", "WH", "VC", "SJ", "GB", "BS", "EX", "BF", "1XB", "BFD", "BMGM", "BV", "CL", "PP", "SKB")
EXCHANGE_COMMISSION = 0.05
ACTIVE_MAX_RATIO = 0.75  # best price is rejected as a likely error beyond this gap to the average


def num(df, *names):
    """First available decimal price column, filling gaps from later names."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for name in names:
        if name in df:
            out = out.fillna(pd.to_numeric(df[name], errors="coerce").astype(float))
    return out.where(out > 1.0)


def stack(df, *outcomes):
    return np.column_stack([num(df, *(o if isinstance(o, tuple) else (o,))) for o in outcomes])


def best_named(price_of):
    """Best price over named bookmakers and the Betfair exchange after commission. price_of maps a prefix to an array."""
    exchange = 1 + (price_of("BFE") - 1) * (1 - EXCHANGE_COMMISSION)
    return np.fmax.reduce([price_of(b) for b in NAMED_BOOKS] + [exchange])


def american(series):
    s = pd.to_numeric(series, errors="coerce").astype(float)
    return np.where(s > 0, 1 + s / 100, np.where(s < 0, 1 + 100 / -s, np.nan))


def settle_line(margin, line):
    """Settle a handicap/total. Returns (win, weight); quarter lines split the stake."""
    margin, line = np.asarray(margin, float), np.asarray(line, float)
    quarter = np.isclose(np.abs(line * 2 - np.round(line * 2)), 0.5)
    off = np.where(quarter, 0.25, 0.0)
    r = (np.sign(margin + line - off) + np.sign(margin + line + off)) / 2
    return np.where(np.isnan(r), np.nan, (r > 0).astype(float)), np.abs(r)


def devig(prices):
    inv = 1 / prices
    return inv / inv.sum(axis=1, keepdims=True)


def block(ev, market, sels, signs, prices, win, weight, line=None):
    """Long selection rows for one market. prices maps source name to an n x k array."""
    n, k = len(ev), len(sels)
    blank = np.full((n, k), np.nan)
    px = {name: np.asarray(prices.get(name, blank), float) for name in ("avg", "b365", "pin", "max", "close", "multi")}
    overround = (1 / px["avg"]).sum(axis=1)
    ok = (overround > 1.0) & (overround < 1.25)
    px["max"] = np.where(1 / px["max"] < ACTIVE_MAX_RATIO / px["avg"], np.nan, px["max"])
    q = {name: devig(px[name]) for name in ("avg", "b365", "pin", "close")}
    line = np.zeros(n) if line is None else np.asarray(line, float)
    parts = []
    for j in range(k):
        parts.append(pd.DataFrame({
            "eid": ev["eid"].to_numpy(), "market": market, "sel": sels[j], "sign": float(signs[j]),
            "line": line, "q_avg": q["avg"][:, j], "q_b365": q["b365"][:, j], "q_pin": q["pin"][:, j],
            "q_close": q["close"][:, j], "px_avg": px["avg"][:, j], "px_b365": px["b365"][:, j],
            "px_max": px["max"][:, j], "px_multi": px["multi"][:, j], "win": win[:, j], "weight": weight[:, j],
        })[ok])
    return pd.concat(parts, ignore_index=True)


def result_1x2(hs, as_):
    d = np.asarray(hs, float) - np.asarray(as_, float)
    win = np.column_stack([d > 0, d == 0, d < 0]).astype(float)
    win[np.isnan(d)] = np.nan
    return win, np.where(np.isnan(win), np.nan, 1.0)


def result_two_way(hs, as_):
    d = np.asarray(hs, float) - np.asarray(as_, float)
    win = np.column_stack([d > 0, d < 0]).astype(float)
    win[np.isnan(d)] = np.nan
    weight = np.where(np.isnan(win), np.nan, (d != 0).astype(float)[:, None])
    return win, weight


def line_market(margin, home_line):
    w1, s1 = settle_line(margin, home_line)
    w2, s2 = settle_line(-np.asarray(margin, float), -np.asarray(home_line, float))
    return np.column_stack([w1, w2]), np.column_stack([s1, s2])


# ---------------------------------------------------------------- soccer

def read_soccer_csv(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    df.columns = [c.replace("ï»¿", "").replace("\ufeff", "").strip() for c in df.columns]
    return df.dropna(subset=["HomeTeam", "AwayTeam", "Date"])


def soccer_frame(df):
    df = df.reset_index(drop=True)
    date = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
    clock = df["Time"].fillna("") if "Time" in df else pd.Series("", index=df.index)
    kickoff = pd.to_datetime(date.dt.strftime("%Y-%m-%d") + " " + clock, format="%Y-%m-%d %H:%M", errors="coerce")
    kickoff = kickoff.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    ev = pd.DataFrame({
        "league": df["Div"], "date": date, "kickoff": kickoff,
        "home": df["HomeTeam"].str.strip(), "away": df["AwayTeam"].str.strip(),
        "hs": pd.to_numeric(df["FTHG"], errors="coerce") if "FTHG" in df else np.nan,
        "as_": pd.to_numeric(df["FTAG"], errors="coerce") if "FTAG" in df else np.nan, "extra": 0.0,
    })
    ev["eid"] = ev["league"] + "|" + date.dt.strftime("%Y-%m-%d") + "|" + ev["home"] + "|" + ev["away"]
    keep = date.notna() & ~ev["eid"].duplicated()
    df, ev = df[keep].reset_index(drop=True), ev[keep].reset_index(drop=True)
    hs, as_ = ev["hs"].to_numpy(float), ev["as_"].to_numpy(float)

    win, weight = result_1x2(hs, as_)
    rows = [block(ev, "1x2", ("home", "draw", "away"), (1, 0, -1), {
        "avg": stack(df, ("AvgH", "BbAvH"), ("AvgD", "BbAvD"), ("AvgA", "BbAvA")),
        "max": stack(df, ("MaxH", "BbMxH"), ("MaxD", "BbMxD"), ("MaxA", "BbMxA")),
        "b365": stack(df, "B365H", "B365D", "B365A"), "pin": stack(df, "PSH", "PSD", "PSA"),
        "close": stack(df, ("AvgCH", "PSCH"), ("AvgCD", "PSCD"), ("AvgCA", "PSCA")),
        "multi": best_named(lambda b: stack(df, b + "H", b + "D", b + "A")),
    }, win, weight)]

    win, weight = line_market(hs + as_, np.full(len(ev), -2.5))
    rows.append(block(ev, "total", ("over", "under"), (1, -1), {
        "avg": stack(df, ("Avg>2.5", "BbAv>2.5"), ("Avg<2.5", "BbAv<2.5")),
        "max": stack(df, ("Max>2.5", "BbMx>2.5"), ("Max<2.5", "BbMx<2.5")),
        "b365": stack(df, "B365>2.5", "B365<2.5"), "pin": stack(df, "P>2.5", "P<2.5"),
        "close": stack(df, "AvgC>2.5", "AvgC<2.5"),
        "multi": best_named(lambda b: stack(df, b + ">2.5", b + "<2.5")),
    }, win, weight, np.full(len(ev), 2.5)))

    def line(*names):
        out = pd.Series(np.nan, index=df.index, dtype=float)
        for name in names:
            if name in df:
                out = out.fillna(pd.to_numeric(df[name], errors="coerce"))
        return out.to_numpy(float)

    ah = line("AHh", "BbAHh")
    b365_ah = line("B365AH", "AHh", "BbAHh")
    close_ah = line("AHCh")
    same = np.isclose(b365_ah, ah)[:, None]
    same_close = np.isclose(close_ah, ah)[:, None]
    win, weight = line_market(hs - as_, ah)
    ah_rows = block(ev, "handicap", ("home", "away"), (1, -1), {
        "avg": stack(df, ("AvgAHH", "BbAvAHH"), ("AvgAHA", "BbAvAHA")),
        "max": stack(df, ("MaxAHH", "BbMxAHH"), ("MaxAHA", "BbMxAHA")),
        "b365": np.where(same, stack(df, "B365AHH", "B365AHA"), np.nan),
        "pin": stack(df, "PAHH", "PAHA"),
        "close": np.where(same_close, stack(df, "AvgCAHH", "AvgCAHA"), np.nan),
        "multi": best_named(lambda b: np.where(same | (b != "B365"), stack(df, b + "AHH", b + "AHA"), np.nan)),
    }, win, weight, ah)
    rows.append(ah_rows[ah_rows["line"].notna()])
    return ev[EVENT_COLS], pd.concat(rows, ignore_index=True)


def soccer(include_fixtures=False):
    paths = sorted((C.RAW / "soccer").glob("*.csv"))
    frames = [read_soccer_csv(p) for p in paths if p.stat().st_size > 200]
    if include_fixtures:
        frames.append(read_soccer_csv(C.RAW / "fixtures.csv"))
    # Results files come first, so a finished match supersedes its fixture row.
    return soccer_frame(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- tennis

def tennis():
    frames = []
    for path in sorted((C.RAW / "tennis").glob("*.xls*")):
        if path.suffix not in (".xls", ".xlsx"):
            continue
        df = pd.read_excel(path)
        df["tour"] = path.name[:3]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["Winner", "Loser", "Date"])
    winner, loser = df["Winner"].astype(str).str.strip(), df["Loser"].astype(str).str.strip()
    # Order players alphabetically so the row layout carries no result information.
    flip = (winner > loser).to_numpy()
    pick = lambda w, l: (np.where(flip, l, w), np.where(flip, w, l))
    raw = lambda name: pd.to_numeric(df[name], errors="coerce").to_numpy(float) if name in df else np.full(len(df), np.nan)
    home, away = pick(winner, loser)
    hs, as_ = pick(raw("Wsets"), raw("Lsets"))
    r1, r2 = pick(raw("WRank"), raw("LRank"))
    done = df["Comment"].astype(str).str.strip().str.lower().eq("completed").to_numpy()
    date = pd.to_datetime(df["Date"], errors="coerce")
    rank = lambda r: np.log(np.where(np.isnan(r) | (r <= 0), 1500, r))
    ev = pd.DataFrame({
        "league": df["tour"], "date": date, "kickoff": pd.NaT, "home": home, "away": away,
        "hs": np.where(done, hs, np.nan), "as_": np.where(done, as_, np.nan), "extra": rank(r2) - rank(r1),
        "surface": df["Surface"].astype(str).str.strip().to_numpy(),
    }).reset_index(drop=True)
    ev["eid"] = ev["league"] + "|" + date.dt.strftime("%Y-%m-%d").to_numpy() + "|" + ev["home"] + "|" + ev["away"]

    def book(name):
        w, l = num(df, name + "W").to_numpy(), num(df, name + "L").to_numpy()
        return np.column_stack(pick(w, l))

    prices = {"avg": book("Avg"), "max": book("Max"), "b365": book("B365"), "pin": book("PS"),
              "multi": best_named(book)}
    keep = (ev["date"].notna() & ~ev["eid"].duplicated()).to_numpy()
    ev = ev[keep].reset_index(drop=True)
    prices = {k: v[keep] for k, v in prices.items()}
    win, weight = result_two_way(ev["hs"], ev["as_"])
    # Retirements and walkovers are treated as void.
    weight = np.where(np.isnan(weight), 0.0, weight)
    win = np.where(np.isnan(win), 0.0, win)
    return ev[EVENT_COLS + ["surface"]], block(ev, "moneyline", ("home", "away"), (1, -1), prices, win, weight)


# ---------------------------------------------------------------- US leagues

NHL_NAMES = {
    "ANA": "Anaheim Ducks", "ARI": "Arizona Coyotes", "PHX": "Arizona Coyotes", "BOS": "Boston Bruins",
    "BUF": "Buffalo Sabres", "CAR": "Carolina Hurricanes", "CBJ": "Columbus Blue Jackets", "CGY": "Calgary Flames",
    "CHI": "Chicago Blackhawks", "COL": "Colorado Avalanche", "DAL": "Dallas Stars", "DET": "Detroit Red Wings",
    "EDM": "Edmonton Oilers", "FLA": "Florida Panthers", "LAK": "Los Angeles Kings", "MIN": "Minnesota Wild",
    "MTL": "Montreal Canadiens", "NJD": "New Jersey Devils", "NSH": "Nashville Predators", "NYI": "New York Islanders",
    "NYR": "New York Rangers", "OTT": "Ottawa Senators", "PHI": "Philadelphia Flyers", "PIT": "Pittsburgh Penguins",
    "SEA": "Seattle Kraken", "SJS": "San Jose Sharks", "STL": "St. Louis Blues", "TBL": "Tampa Bay Lightning",
    "TOR": "Toronto Maple Leafs", "UTA": "Utah Mammoth", "VAN": "Vancouver Canucks", "VGK": "Vegas Golden Knights",
    "WPG": "Winnipeg Jets", "WSH": "Washington Capitals",
}


def ascii_name(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip()


def us_games(competition):
    g = pd.read_parquet(C.RAW / "kaggle_us" / "games.parquet")
    g = g[g["competition"] == competition].copy()
    g["date"] = pd.to_datetime(g["date"])
    g = g.drop_duplicates(["date", "home_team", "away_team"])
    if competition != "NCAA Men":  # removes all-star and exhibition sides
        counts = pd.concat([g["home_team"], g["away_team"]]).value_counts()
        g = g[g["home_team"].map(counts).ge(100) & g["away_team"].map(counts).ge(100)]
    return g.sort_values(["date", "game_id"]).reset_index(drop=True)


def us_events(g, league):
    return pd.DataFrame({
        "eid": league + "|" + g["game_id"].astype(str), "league": league, "date": g["date"], "kickoff": pd.NaT,
        "home": g["home_team"].map(ascii_name), "away": g["away_team"].map(ascii_name),
        "hs": g["home_score"].astype(float), "as_": g["away_score"].astype(float), "extra": 0.0,
    })[EVENT_COLS]


def basketball(competition, league):
    g = us_games(competition)
    ev = us_events(g, league)
    prices = {"avg": np.column_stack([num(g, "avg_home_odds"), num(g, "avg_away_odds")])}
    o = pd.read_parquet(C.RAW / "kaggle_us" / "closing_odds.parquet")
    o = o[(o["market"] == "moneyline") & o["line_active"].fillna(True).astype(bool)]
    o = o[~o["bookmaker"].isin(["Betfair Exchange"])]  # exchange prices exclude commission
    best = o.groupby("game_id")[["home_odds", "away_odds"]].max().reindex(g["game_id"])
    b365 = o[o["bookmaker"] == "bet365"].groupby("game_id")[["home_odds", "away_odds"]].last().reindex(g["game_id"])
    if len(best.dropna()) > 1000:  # individual bookmaker coverage is only meaningful for NCAA
        prices["max"] = best.to_numpy(float)
        prices["b365"] = b365.where(b365 > 1).to_numpy(float)
    win, weight = result_two_way(ev["hs"], ev["as_"])
    return ev, block(ev, "moneyline", ("home", "away"), (1, -1), prices, win, weight)


def nhl():
    g = us_games("NHL")
    ev = us_events(g, "nhl")
    api = []
    for path in sorted((C.RAW / "nhl").glob("*.json")):
        api += json.loads(path.read_text())
    api = pd.DataFrame(api, columns=["date", "home", "away", "h", "a", "period"])
    api["date"] = pd.to_datetime(api["date"])
    api["home"], api["away"] = api["home"].map(NHL_NAMES), api["away"].map(NHL_NAMES)
    lookup = {(r.date, r.home, r.away): (r.h, r.a, r.period) for r in api.itertuples()}
    reg = np.full((len(ev), 2), np.nan)
    for i, r in enumerate(ev.itertuples()):
        for shift in (0, -1, 1):  # source dates can differ by time zone
            hit = lookup.get((r.date + pd.Timedelta(days=shift), r.home, r.away))
            if hit and hit[0] == r.hs and hit[1] == r.as_:
                reg[i] = (r.hs, r.as_) if hit[2] == "REG" else (0, 0)
                break
    prices = {"avg": np.column_stack([num(g, "avg_home_odds"), num(g, "avg_draw_odds"), num(g, "avg_away_odds")])}
    win, weight = result_1x2(reg[:, 0], reg[:, 1])
    return ev, block(ev, "1x2", ("home", "draw", "away"), (1, 0, -1), prices, win, weight)


def nfl():
    g = pd.read_csv(C.RAW / "nfl_games.csv", low_memory=False)
    g["date"] = pd.to_datetime(g["gameday"])
    g = g.sort_values(["date", "game_id"]).reset_index(drop=True)
    kickoff = pd.to_datetime(g["gameday"] + " " + g["gametime"], format="%Y-%m-%d %H:%M", errors="coerce")
    moved = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    ev = pd.DataFrame({
        "eid": "nfl|" + g["game_id"], "league": "nfl", "date": g["date"],
        "kickoff": kickoff.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC"),
        "home": g["home_team"].replace(moved), "away": g["away_team"].replace(moved),
        "hs": g["home_score"].astype(float), "as_": g["away_score"].astype(float), "extra": 0.0,
    })[EVENT_COLS]
    hs, as_ = ev["hs"].to_numpy(), ev["as_"].to_numpy()
    pair = lambda a, b: {"avg": np.column_stack([american(g[a]), american(g[b])])}
    win, weight = result_two_way(hs, as_)
    rows = [block(ev, "moneyline", ("home", "away"), (1, -1), pair("home_moneyline", "away_moneyline"), win, weight)]
    home_line = -pd.to_numeric(g["spread_line"], errors="coerce").to_numpy(float)
    win, weight = line_market(hs - as_, home_line)
    rows.append(block(ev, "handicap", ("home", "away"), (1, -1), pair("home_spread_odds", "away_spread_odds"),
                      win, weight, home_line))
    total = pd.to_numeric(g["total_line"], errors="coerce").to_numpy(float)
    win, weight = line_market(hs + as_, -total)
    rows.append(block(ev, "total", ("over", "under"), (1, -1), pair("over_odds", "under_odds"), win, weight, total))
    out = pd.concat(rows, ignore_index=True)
    return ev, out[out["line"].notna()]


def load(sport, include_fixtures=False):
    if sport == "soccer":
        return soccer(include_fixtures)
    return {
        "tennis": tennis, "nfl": nfl, "nhl": nhl,
        "nba": lambda: basketball("NBA", "nba"), "ncaa": lambda: basketball("NCAA Men", "ncaa"),
    }[sport]()
