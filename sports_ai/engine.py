"""Paper-trading engine: predict, log, notify, settle, report. No betting capability exists."""
import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import requests

from . import backtest as B
from . import config as C
from . import data, download, features, models

LIVE_SPORTS = ("soccer", "nfl")  # sports whose free source publishes upcoming priced fixtures
TRACK = "single"
MAX_FEED_AGE = timedelta(hours=96)
HORIZON = timedelta(days=7)
LEAD = timedelta(minutes=10)
VOID_AFTER = timedelta(days=14)
WEBHOOK_ENV = "SPORTS_AI_DISCORD_WEBHOOK"

SCHEMA = """
CREATE TABLE IF NOT EXISTS picks (
  id INTEGER PRIMARY KEY, created_utc TEXT NOT NULL, model_version TEXT NOT NULL, eid TEXT NOT NULL,
  sport TEXT NOT NULL, league TEXT NOT NULL, home TEXT NOT NULL, away TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
  market TEXT NOT NULL, sel TEXT NOT NULL, line REAL NOT NULL, price REAL NOT NULL, prob REAL NOT NULL, ev REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', pnl REAL, clv REAL, settled_utc TEXT,
  pick_notified INTEGER NOT NULL DEFAULT 0, result_notified INTEGER NOT NULL DEFAULT 0,
  UNIQUE (eid, market)
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, started_utc TEXT NOT NULL, finished_utc TEXT, status TEXT NOT NULL, detail TEXT
);
"""


def now():
    return datetime.now(timezone.utc)


@contextmanager
def database():
    C.STATE.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.STATE / "paper.sqlite3", timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


@contextmanager
def lock():
    """Prevent overlapping runs; a lock left by a crash expires after two hours."""
    C.STATE.mkdir(parents=True, exist_ok=True)
    path = C.STATE / "run.lock"
    if path.exists() and time.time() - path.stat().st_mtime > 7200:
        path.unlink()
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("Another run is in progress.")
    try:
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


def load_rules():
    path = C.RESULTS / C.EXPERIMENT / "rules.json"
    text = path.read_text()
    version = f"{C.EXPERIMENT}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    rules = {}
    for key, rule in json.loads(text).items():
        segment, track = key.split("|")
        if rule and track == TRACK:
            rules[segment] = rule
    return version, rules


def feed_problem(sport):
    """Reason the feed is unusable, or None when it is fresh."""
    path = C.RAW / ("fixtures.csv" if sport == "soccer" else "nfl_games.csv")
    if not path.exists():
        return "feed file missing"
    stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    meta = path.with_suffix(path.suffix + ".meta")
    if meta.exists():
        stamp = pd.to_datetime(meta.read_text(), utc=True).to_pydatetime()
    age = now() - stamp
    return f"feed is {age.total_seconds() / 3600:.0f}h old" if age > MAX_FEED_AGE else None


def fitted(sport, market, version, train):
    """Models refit when the settled history changes, otherwise restored from the checkpoint."""
    key = f"{version}-{len(train)}-{train['date'].max():%Y%m%d}"
    path = C.STATE / "models" / f"{sport}-{market}.joblib"
    if path.exists():
        saved = joblib.load(path)
        if saved["key"] == key:
            return saved["models"]
    fit = models.fit(train)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"key": key, "models": fit}, path)
    return fit


def candidates(df, rule, market, sport, version, moment):
    seg = df[(df["market"] == market) & df["q_avg"].notna()]
    train = seg[seg["weight"].notna() & (seg["date"] < pd.Timestamp(moment.date()))]
    kick = seg["kickoff"]
    upcoming = seg[seg["weight"].isna() & (kick > moment + LEAD) & (kick < moment + HORIZON)]
    if len(train) < C.MIN_TRAIN_ROWS or upcoming.empty:
        return upcoming.iloc[0:0]
    upcoming = upcoming.reset_index(drop=True)
    probs = models.predict(fitted(sport, market, version, train), upcoming)
    picks = B.choose(upcoming, probs[rule["model"]], f"px_{TRACK}", rule["cap"])
    picks = picks[picks["ev"] > rule["threshold"]]
    out = upcoming.loc[picks.index].copy()
    out[["ev", "p", "price"]] = picks[["ev", "p", "price"]]
    return out


def predict(con, frames, version, rules, problems):
    added = 0
    moment = now()
    for segment, rule in rules.items():
        sport, market = segment.split(":")
        if sport not in frames or problems.get(sport):
            continue
        for r in candidates(frames[sport], rule, market, sport, version, moment).itertuples():
            cur = con.execute(
                "INSERT OR IGNORE INTO picks (created_utc, model_version, eid, sport, league, home, away, kickoff_utc,"
                " market, sel, line, price, prob, ev) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (moment.isoformat(), version, r.eid, sport, r.league, r.home, r.away, r.kickoff.isoformat(),
                 market, r.sel, float(r.line), float(r.price), float(r.p), float(r.ev)))
            added += cur.rowcount
    con.commit()
    return added


def grade(market, sel, line, hs, as_):
    """(win, weight) for one selection from the final score."""
    margin, total = hs - as_, hs + as_
    if market == "1x2":
        return float({"home": margin > 0, "draw": margin == 0, "away": margin < 0}[sel]), 1.0
    if market == "moneyline":
        return float(margin > 0 if sel == "home" else margin < 0), float(margin != 0)
    value, offset = {
        ("handicap", "home"): (margin, line), ("handicap", "away"): (-margin, -line),
        ("total", "over"): (total, -line), ("total", "under"): (-total, line),
    }[market, sel]
    win, weight = data.settle_line(value, offset)
    return float(win), float(weight)


def settle(con, frames):
    done = 0
    pending = con.execute("SELECT * FROM picks WHERE status = 'pending'").fetchall()
    for sport, df in frames.items():
        mine = [p for p in pending if p["sport"] == sport]
        if not mine:
            continue
        rows = df[df["eid"].isin({p["eid"] for p in mine})].drop_duplicates(["eid", "market", "sel"])
        rows = rows.set_index(["eid", "market", "sel"])
        scores = rows.reset_index().drop_duplicates("eid").set_index("eid")[["hs", "as_"]]
        for p in mine:
            pnl = clv = None
            if p["eid"] in scores.index and scores.loc[p["eid"]].notna().all():
                hs, as_ = scores.loc[p["eid"]]
                win, weight = grade(p["market"], p["sel"], p["line"], hs, as_)
                pnl = weight * (win * p["price"] - 1)
                status = "void" if weight == 0 else "won" if win else "lost"
                key = (p["eid"], p["market"], p["sel"])
                if key in rows.index and rows.loc[key, "line"] == p["line"] and rows.loc[key, "q_close"] > 0:
                    clv = float(p["price"] * rows.loc[key, "q_close"] - 1)
            elif now() - datetime.fromisoformat(p["kickoff_utc"]) > VOID_AFTER:
                status, pnl = "void", 0.0
            else:
                continue
            con.execute("UPDATE picks SET status=?, pnl=?, clv=?, settled_utc=? WHERE id=? AND status='pending'",
                        (status, float(pnl), clv, now().isoformat(), p["id"]))
            done += 1
    con.commit()
    return done


def label(p):
    line = "" if p["market"] in ("1x2", "moneyline") else f" {p['line']:+g}" if p["market"] == "handicap" else f" {p['line']:g}"
    if p["market"] == "handicap" and p["sel"] == "away":
        line = f" {-p['line']:+g}"
    return f"{p['league']} {p['home']} v {p['away']}: {p['market']} {p['sel']}{line} @ {p['price']:.2f}"


def notify(con):
    """Send unsent messages. Each row is flagged only after Discord accepts it."""
    url = os.environ.get(WEBHOOK_ENV)
    if not url:
        return 0
    if not url.startswith(("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/")):
        raise ValueError(f"{WEBHOOK_ENV} is not a Discord webhook URL")
    sent = 0
    queues = (
        ("pick_notified", "SELECT * FROM picks WHERE pick_notified=0 AND status='pending' AND kickoff_utc > ? ORDER BY id",
         (now().isoformat(),),
         lambda p: f"PAPER {label(p)} | model {p['prob']:.1%} | EV {p['ev']:+.1%} | kickoff {p['kickoff_utc'][:16]} UTC"),
        ("result_notified", "SELECT * FROM picks WHERE result_notified=0 AND status!='pending' ORDER BY id", (),
         lambda p: f"{p['status'].upper()} {p['pnl']:+.2f}u {label(p)}"),
    )
    for flag, query, args, text in queues:
        rows = con.execute(query, args).fetchall()
        for i in range(0, len(rows), 15):
            chunk = rows[i:i + 15]
            r = requests.post(url, timeout=20, json={
                "content": "\n".join(text(p) for p in chunk)[:1990], "allowed_mentions": {"parse": []}})
            if not r.ok:
                print(f"Discord returned {r.status_code}; will retry next run")
                return sent
            con.executemany(f"UPDATE picks SET {flag}=1 WHERE id=?", [(p["id"],) for p in chunk])
            con.commit()
            sent += len(chunk)
            time.sleep(1)
    return sent


def performance(df):
    settled = df[df["status"] != "pending"].sort_values("settled_utc")
    live = settled[settled["status"] != "void"]
    profit = settled["pnl"].sum()
    lines = [
        f"Selections {len(df)} | pending {(df['status'] == 'pending').sum()} | won {(df['status'] == 'won').sum()}"
        f" | lost {(df['status'] == 'lost').sum()} | void {(df['status'] == 'void').sum()}",
        f"Net profit {profit:+.2f}u | ROI {profit / len(live):+.2%}" if len(live) else "No settled selections yet",
    ]
    if len(live):
        lines.append(f"Maximum drawdown {B.drawdown(settled['pnl']):.2f}u")
        if live["clv"].notna().any():
            lines.append(f"Average closing-line value {live['clv'].mean():+.2%} over {live['clv'].notna().sum()} selections")
    return lines


def report(con):
    df = pd.read_sql("SELECT * FROM picks", con)
    lines = [f"Paper report {now():%Y-%m-%d %H:%M} UTC", f"Target +{C.TARGET_UNITS:.0f}u per six months", "", "All time",
             *performance(df)]
    for (sport, market), part in df.groupby(["sport", "market"]):
        lines += ["", f"{sport} {market}", *performance(part)]
    pending = df[df["status"] == "pending"].sort_values("kickoff_utc")
    if len(pending):
        lines += ["", "Pending"] + [f"{p['kickoff_utc'][:16]} {label(p)} EV {p['ev']:+.1%}" for _, p in pending.iterrows()]
    text = "\n".join(lines) + "\n"
    (C.STATE / "report.txt").write_text(text, encoding="utf-8")

    monday = (now() - timedelta(days=now().weekday())).date()
    begin, end = str(monday - timedelta(days=7)), str(monday)
    weekly = C.STATE / "weekly" / f"{begin}.txt"
    if not weekly.exists():
        week = df[(df["settled_utc"].fillna("") >= begin) & (df["settled_utc"].fillna("") < end)]
        weekly.parent.mkdir(parents=True, exist_ok=True)
        weekly.write_text("\n".join([f"Selections settled {begin} to {end}", *performance(week)]) + "\n", encoding="utf-8")
    return text


def run(refresh=True):
    with lock(), database() as con:
        con.execute("UPDATE runs SET status='interrupted' WHERE status='running'")
        run_id = con.execute("INSERT INTO runs (started_utc, status) VALUES (?, 'running')", (now().isoformat(),)).lastrowid
        con.commit()
        try:
            version, rules = load_rules()
            problems = {}
            if refresh:
                for sport, jobs in (("soccer", (lambda: download.soccer(live_only=True), download.fixtures)),
                                    ("nfl", (download.nfl,))):
                    try:
                        for job in jobs:
                            job()
                    except requests.RequestException as exc:
                        problems[sport] = f"download failed: {type(exc).__name__}"
            for sport in LIVE_SPORTS:
                problems.setdefault(sport, feed_problem(sport))
            needed = {s.split(":")[0] for s in rules} | {
                r["sport"] for r in con.execute("SELECT DISTINCT sport FROM picks WHERE status='pending'")}
            frames = {s: features.build(s, include_fixtures=True) for s in LIVE_SPORTS if s in needed}
            settled = settle(con, frames)
            added = predict(con, frames, version, rules, problems)
            sent = notify(con)
            text = report(con)
            active = sorted(s for s in rules if s.split(":")[0] in LIVE_SPORTS)
            detail = dict(version=version, active_segments=active, added=added, settled=settled, notified=sent,
                          problems={k: v for k, v in problems.items() if v})
            con.execute("UPDATE runs SET finished_utc=?, status='ok', detail=? WHERE id=?",
                        (now().isoformat(), json.dumps(detail), run_id))
        except BaseException as exc:
            con.execute("UPDATE runs SET finished_utc=?, status='failed', detail=? WHERE id=?",
                        (now().isoformat(), type(exc).__name__, run_id))
            con.commit()
            raise
    print(json.dumps(detail, indent=2))
    print(text)
