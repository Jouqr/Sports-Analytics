"""Strictly pregame features. Games on one date never inform each other."""
import numpy as np
import pandas as pd

from . import config as C
from . import data

STATE_COLS = ["elo_diff", "form_diff", "exp_margin", "exp_total", "rest_diff", "load_diff", "experience"]


class Team:
    __slots__ = ("elo", "scored", "conceded", "played", "n")

    def __init__(self, base):
        self.elo, self.scored, self.conceded, self.played, self.n = 1500.0, base, base, [], 0


def team_features(ev, sport):
    """ev must be sorted by date. Returns one row of pregame state per event."""
    cfg = C.SPORTS[sport]
    k, home_adv, alpha = cfg["k"], cfg["home"], cfg["alpha"]
    base = cfg["base"]
    teams, pending, today = {}, [], None
    out = np.zeros((len(ev), len(STATE_COLS)))

    def flush():
        nonlocal base
        for h, a, hs, as_, day in pending:
            margin = hs - as_
            expected = 1 / (1 + 10 ** (-(h.elo - a.elo + home_adv) / 400))
            actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
            step = k * np.log1p(abs(margin)) * (actual - expected) if margin else k * 0.7 * (actual - expected)
            h.elo += step
            a.elo -= step
            for t, f, g in ((h, hs, as_), (a, as_, hs)):
                rate = max(alpha, 1 / (t.n + 2))
                t.scored += rate * (f - t.scored)
                t.conceded += rate * (g - t.conceded)
                t.n += 1
                t.played = [d for d in t.played if day - d <= 14] + [day]
            base += 0.002 * ((hs + as_) / 2 - base)
        pending.clear()

    days = ev["date"].to_numpy("datetime64[D]").astype(int)
    for i, (day, home, away, hs, as_) in enumerate(zip(days, ev["home"], ev["away"], ev["hs"], ev["as_"])):
        if day != today:
            flush()
            today = day
        pair = []
        for name in (home, away):
            t = teams.get(name)
            if t is None:
                t = teams[name] = Team(base)
            if t.played and day - t.played[-1] > 90:  # off-season regression to the mean
                t.elo = 1500 + 0.75 * (t.elo - 1500)
                t.played = []
            pair.append(t)
        h, a = pair
        hf, af = (h.scored + a.conceded) / 2, (a.scored + h.conceded) / 2
        rest = [min(day - t.played[-1], 14) if t.played else 14 for t in pair]
        load = [sum(day - d <= 7 for d in t.played) for t in pair]
        out[i] = (
            (h.elo - a.elo) / 100, (h.scored - h.conceded) - (a.scored - a.conceded), hf - af, hf + af,
            rest[0] - rest[1], load[0] - load[1], np.log1p(min(h.n, a.n)),
        )
        if hs == hs and as_ == as_:
            pending.append((h, a, hs, as_, day))
    return pd.DataFrame(out, columns=STATE_COLS, index=ev.index)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def build(sport, include_fixtures=False):
    """All selection rows for a sport with features attached, in date order."""
    ev, rows = data.load(sport, include_fixtures)
    ev = ev.sort_values(["date", "eid"], kind="stable").reset_index(drop=True)
    ev = pd.concat([ev, team_features(ev, sport)], axis=1)
    ev["surface_elo"] = (pd.concat([team_features(g, sport)["elo_diff"] for _, g in ev.groupby("surface")])
                         if "surface" in ev else 0.0)
    ev["ek"] = np.arange(len(ev))
    df = rows.merge(ev, on="eid", how="inner")
    df["sport"] = sport
    sign, total = df["sign"], df["market"].eq("total")
    side = sign.where(~total, 0.0)
    df["f_mkt"] = logit(df["q_avg"])
    df["f_b365"] = (logit(df["q_b365"]) - df["f_mkt"]).fillna(0.0)
    df["f_pin"] = (logit(df["q_pin"]) - df["f_mkt"]).fillna(0.0)
    df["f_spread"] = np.log(df["px_max"] / df["px_avg"]).fillna(0.0)
    df["f_elo"] = side * df["elo_diff"]
    df["f_form"] = side * df["form_diff"]
    df["f_margin"] = side * (df["exp_margin"] + df["line"].where(df["market"].eq("handicap"), 0.0))
    df["f_total"] = np.where(total, sign * (df["exp_total"] - df["line"]), 0.0)
    df["f_rest"] = side * df["rest_diff"]
    df["f_load"] = side * df["load_diff"]
    df["f_extra"] = side * df["extra"]
    df["f_even"] = np.where(sign == 0, df["elo_diff"].abs(), 0.0)
    df["f_sign"] = sign
    df["f_draw"] = (sign == 0).astype(float)
    df["f_exp"] = df["experience"]
    df["f_surface"] = side * df["surface_elo"]
    df["px_single"] = df["px_b365"].fillna(df["px_avg"]) if df["px_b365"].notna().any() else df["px_avg"]
    if df["px_b365"].notna().any():
        df["px_single"] = df["px_b365"]  # never substitute an average for a missing bookmaker price
    df["px_best"] = df["px_max"]
    return df.sort_values(["date", "ek", "market"], kind="stable").reset_index(drop=True)
