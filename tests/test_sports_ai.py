import numpy as np
import pandas as pd
import pytest

from sports_ai import backtest as B
from sports_ai import config as C
from sports_ai import data, engine, features, learning


@pytest.mark.parametrize("margin,line,win,weight", [
    (1, -0.5, 1, 1), (0, -0.5, 0, 1), (1, -1.0, 0, 0), (1, -0.75, 1, 0.5), (1, -1.25, 0, 0.5),
    (0, 0.25, 1, 0.5), (0, -0.25, 0, 0.5), (2, -1.75, 1, 0.5),
])
def test_line_settlement(margin, line, win, weight):
    w, s = data.settle_line(margin, line)
    assert s == weight
    if weight:
        assert w == win


def test_missing_scores_stay_unsettled():
    win, weight = data.result_1x2([np.nan, 1], [np.nan, 1])
    assert np.isnan(win[0]).all() and np.isnan(weight[0]).all()
    assert win[1].tolist() == [0, 1, 0]


def test_american_odds():
    assert data.american(pd.Series([150, -200])).tolist() == [2.5, 1.5]


def make_events(scores):
    n = len(scores)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="3D"), "home": ["A", "B"] * (n // 2),
        "away": ["B", "A"] * (n // 2), "hs": [s[0] for s in scores], "as_": [s[1] for s in scores]}).astype({"hs": float, "as_": float})


def test_features_ignore_current_and_future_results():
    scores = [(1, 0), (2, 2), (0, 3), (1, 1), (4, 0), (2, 1)]
    base = features.team_features(make_events(scores), "soccer")
    changed = features.team_features(make_events(scores[:3] + [(9, 0), (0, 9), (9, 9)]), "soccer")
    pd.testing.assert_frame_equal(base.iloc[1:4], changed.iloc[1:4])
    assert not base.iloc[4].equals(changed.iloc[4])


def test_same_day_results_are_not_shared():
    ev = make_events([(5, 0), (0, 0)])
    ev["date"] = pd.Timestamp("2024-01-01")
    out = features.team_features(ev, "soccer")
    assert out["elo_diff"].tolist() == [0, 0]


def bets_frame():
    return pd.DataFrame({
        "ek": [1, 1, 2, 2], "date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-02"] * 2),
        "px_single": [2.2, 1.8, 3.0, 1.4], "win": [1.0, 0.0, 0.0, 1.0], "weight": [1.0] * 4, "q_close": [0.5] * 4})


def test_one_pick_per_event_and_profit():
    df = bets_frame()
    picks = B.choose(df, pd.Series([0.5, 0.6, 0.4, 0.5]), "px_single", 15.0)
    assert picks.index.tolist() == [0, 2]
    bets = B.settle(df, picks)
    assert bets["pnl"].tolist() == pytest.approx([1.2, -1.0])
    m = B.metrics(bets)
    assert (m["wins"], m["losses"], m["max_drawdown"]) == (1, 1, 1.0)
    assert m["profit"] == pytest.approx(0.2)


def test_selection_uses_only_earlier_periods():
    row = dict(segment="s", track="single", model="m", cap=3.0, threshold=0.0, n=400, profit=60.0, sumsq=400.0)
    grid = pd.DataFrame([dict(row, period="2020H1", profit=-60.0), dict(row, period="2020H2", profit=500.0)])
    assert B.select(grid, "s", "single", "2020H2") is None
    assert B.select(grid, "s", "single", "2021H1")["model"] == "m"


def test_exchange_price_is_net_of_commission():
    prices = {"B365": [[2.0]], "BFE": [[2.2]]}
    got = data.best_named(lambda b: np.array(prices.get(b, [[np.nan]])))
    assert got[0, 0] == pytest.approx(2.14)


def learning_frame(n=1600, seed=3):
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.3, 0.7, n)
    won = rng.random(n) < q
    df = pd.DataFrame({
        "ek": np.repeat(np.arange(n), 2), "date": np.repeat(pd.date_range("2014-01-01", "2016-06-30", periods=n).normalize(), 2),
        "sel": ["home", "away"] * n, "q_avg": np.column_stack([q, 1 - q]).ravel(),
        "win": np.column_stack([won, ~won]).ravel().astype(float), "weight": 1.0})
    for c in learning.FEATURES:
        df[c] = rng.normal(size=2 * n)
    df["f_mkt"] = features.logit(df["q_avg"])
    for c in ("px_single", "px_multi", "px_best"):
        df[c] = 0.98 / df["q_avg"]
    return df.reindex(columns=list(dict.fromkeys([*df.columns, *learning.COLUMNS])))


def test_replay_never_sees_the_quarter_it_predicts():
    df = learning_frame()
    changed = df.copy()
    late = changed["date"] >= "2015-10-01"
    changed.loc[late, "win"] = 1 - changed.loc[late, "win"]
    cols = [f"p_{m}" for m in learning.MODELS]
    a, b = learning.replay(df), learning.replay(changed)
    early, after = a["date"] < "2016-01-01", a["date"] >= "2016-01-01"
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])
    assert not np.allclose(a.loc[after, cols], b.loc[after, cols])


def test_rule_learning_ignores_current_and_future_months():
    rng = np.random.default_rng(5)
    months = pd.period_range("2015-01", "2020-12", freq="M")
    shape = (len(learning.CONFIGS), len(months))
    table = np.stack([np.full(shape, 40.0), rng.normal(0.5, 6, shape), np.full(shape, 40.0)])
    changed = table.copy()
    cut = months.get_loc(pd.Period("2019-06", "M"))
    changed[1, :, cut:] = rng.normal(0, 60, (shape[0], shape[1] - cut))
    a, b = (learning.learn({"s": t}, months)[0] for t in (table, changed))
    known = [r for r in a if r["month"] <= "2019-06"]
    assert known == b[:len(known)]
    assert a != b


@pytest.mark.parametrize("args,expected", [
    (("1x2", "draw", 0, 1, 1), (1, 1)), (("moneyline", "home", 0, 3, 3), (0, 0)),
    (("handicap", "away", -0.5, 1, 1), (1, 1)), (("total", "over", 2.5, 2, 1), (1, 1)),
    (("total", "under", 47.0, 27, 20), (0, 0)),
])
def test_paper_grading(args, expected):
    win, weight = engine.grade(*args)
    assert weight == expected[1]
    if weight:
        assert win == expected[0]


def test_late_results_are_learned_without_changing_predictions():
    known = pd.DataFrame({"eid": ["a", "b"], "sel": "home", "win": [1.0, np.nan], "weight": [1.0, np.nan],
                          "q_close": np.nan, "p_market": [0.4, 0.6]}, index=[7, 9])
    source = pd.DataFrame({"eid": ["b", "a"], "sel": "home", "win": [0.0, 0.0], "weight": 1.0, "q_close": 0.5})
    got = learning.add_late_results(known, source)
    assert got["win"].tolist() == [1.0, 0.0] and got["weight"].tolist() == [1.0, 1.0]
    assert got["p_market"].tolist() == [0.4, 0.6]


def test_only_unplayed_games_inside_the_window_become_picks():
    moment = engine.now()
    hours = [5, 5, 0, 24 * 9]  # upcoming, already settled, about to start, too far ahead
    pred = pd.DataFrame({"ek": range(4), "kickoff": [moment + pd.Timedelta(hours=h) for h in hours],
                         "weight": [np.nan, 1.0, np.nan, np.nan], "p_market": 0.6, "px_single": 2.0})
    rule = dict(model="market", cap=3.0, threshold=0.05)
    assert engine.candidates(pred, rule, moment).index.tolist() == [0]
    assert engine.candidates(pred, dict(rule, threshold=0.25), moment).empty


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "STATE", tmp_path)
    return tmp_path


def pick(con, eid="x", kickoff="2024-01-01T12:00:00+00:00"):
    return con.execute(
        "INSERT OR IGNORE INTO picks (created_utc, model_version, eid, sport, league, home, away, kickoff_utc, market,"
        " sel, line, price, prob, ev) VALUES ('t','v',?,'soccer','E0','A','B',?,'1x2','home',0,2.5,0.5,0.25)",
        (eid, kickoff)).rowcount


def test_ledger_deduplicates_and_settles_once(state):
    df = pd.DataFrame([dict(eid="x", market="1x2", sel="home", line=0.0, hs=2.0, as_=0.0, q_close=0.45)])
    with engine.database() as con:
        assert pick(con) == 1
        assert pick(con) == 0
        assert engine.settle(con, {"soccer": df}) == 1
        assert engine.settle(con, {"soccer": df}) == 0
        row = con.execute("SELECT * FROM picks").fetchone()
        assert (row["status"], row["pnl"]) == ("won", 1.5)
        assert row["clv"] == pytest.approx(0.125)


def test_unplayed_match_is_eventually_void(state):
    empty = pd.DataFrame(columns=["eid", "market", "sel", "line", "hs", "as_", "q_close"])
    with engine.database() as con:
        pick(con, "old")
        pick(con, "soon", (engine.now() + pd.Timedelta(hours=5)).isoformat())
        engine.settle(con, {"soccer": empty})
        got = {r["eid"]: r["status"] for r in con.execute("SELECT eid, status FROM picks")}
    assert got == {"old": "void", "soon": "pending"}


def test_lock_blocks_overlap(state):
    with engine.lock():
        with pytest.raises(SystemExit):
            with engine.lock():
                pass
    assert not (state / "run.lock").exists()


def test_failed_discord_delivery_is_retried(state, monkeypatch):
    class Reply:
        ok, status_code = False, 500
    monkeypatch.setenv(engine.WEBHOOK_ENV, "https://discord.com/api/webhooks/1/x")
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: Reply)
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    with engine.database() as con:
        pick(con, "soon", (engine.now() + pd.Timedelta(hours=5)).isoformat())
        assert engine.notify(con) == 0
        Reply.ok = True
        assert engine.notify(con) == 1
        assert engine.notify(con) == 0
