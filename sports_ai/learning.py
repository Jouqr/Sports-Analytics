"""EXP-004: self-learning engine, replayed through history with every result hidden until after its prediction.

Three things are relearned as results arrive:
  1. the probability models, refitted every quarter;
  2. a stacked blend, trained only on the models' own earlier out-of-sample predictions;
  3. the betting rule for each market, and the learning settings that choose it, updated every month.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import backtest as B
from . import config as C
from . import features
from .features import logit
from .models import FEATURES as BASE_FEATURES

EXPERIMENT = "EXP-004"
OUT = C.RESULTS / EXPERIMENT
SEGMENTS = {s: C.SEGMENTS[s] for s in ("soccer", "tennis", "nfl")}
# NBA, NHL and NCAA are left out: NCAA prices from the shared source leaked results in 2025-26, and the other two
# could not be checked.
FEATURES = BASE_FEATURES + ["f_surface"]
MARKET_FEATURES = ["f_mkt", "f_b365", "f_pin", "f_spread", "f_sign", "f_draw"]
EXPERTS = ("recalibrated", "logistic", "recent", "boosted", "residual")
MODELS = ("market", *EXPERTS, "stacked")
TRACKS = {
    "single": "One bookmaker: bet365 (NFL: the single recorded price)",
    "multi": "Best of the named bookmakers and Betfair exchange after 5% commission",
    "best": "Best price recorded anywhere (upper bound, needs an account everywhere)",
}
FIRST_QUARTER, FIRST_MONTH = "2015Q1", "2018-01"
MAX_PRICE_GAP = 1.25  # a price this far above the market average is treated as a typing error
STACK_QUARTERS = 12
HALF_LIVES = (12, 36, 1200)  # months; 1200 is effectively no forgetting
MIN_TS = (0.0, 1.0, 2.0)
# What a rule is judged on. Each entry is a trial; the last lets the engine choose between the other three.
TRIALS = {
    "T1 reliability": ("reliability",),
    "T2 total profit": ("profit",),
    "T3 closing price": ("closing",),
    "T4 self-chosen": ("reliability", "profit", "closing"),
}


def designs_for(objectives):
    return [(o, h, t) for o in objectives for h in HALF_LIVES for t in MIN_TS]


DESIGNS = designs_for(("reliability",))
CONFIGS = [(m, c, t) for m in MODELS for c in C.ODDS_CAPS for t in C.EV_THRESHOLDS]

PROTOCOL = dict(
    experiment=EXPERIMENT, segments=SEGMENTS, models=MODELS, tracks=TRACKS, first_prediction=FIRST_QUARTER,
    first_selection=FIRST_MONTH, model_refit="quarterly", rule_update="monthly", odds_caps=C.ODDS_CAPS,
    ev_thresholds=C.EV_THRESHOLDS, min_prior_selections=C.MIN_PRIOR_SELECTIONS, half_lives_months=HALF_LIVES,
    min_t=MIN_TS, trials=TRIALS, trials_note="T2 to T4 were designed after seeing the T1 results", stake="one unit, one selection per event and market",
    result="profit per half-year of the path the engine chose itself from earlier results only",
    target="at least +250u in every half-year; a single good half-year does not count as reaching it",
    already_seen="2026 was scored in EXP-003, so it is not an independent test here. Only future paper results are.",
)


def fit(train):
    train = train[train["weight"] > 0]
    age = (train["date"].max() - train["date"]).dt.days.to_numpy()
    stake = train["weight"].to_numpy()
    y = train["win"].to_numpy().astype(int)
    slow, fast = stake * 0.5 ** (age / 1825), stake * 0.5 ** (age / 365)

    def linear(cols, c, w):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
        return m.fit(train[cols].to_numpy(), y, logisticregression__sample_weight=w)

    x = train[FEATURES].to_numpy()
    trees = dict(max_leaf_nodes=8, l2_regularization=10.0, early_stopping=False, random_state=7)
    return {
        "recalibrated": linear(MARKET_FEATURES, 1.0, slow),
        "logistic": linear(FEATURES, 0.05, slow),
        "recent": linear(FEATURES, 0.01, fast),
        "boosted": HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=200, min_samples_leaf=300,
            monotonic_cst=[1] + [0] * (len(FEATURES) - 1), **trees).fit(x, y, sample_weight=slow),
        # Learns only where the market has been wrong, so it falls back to the market when it finds nothing.
        "residual": HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=100, min_samples_leaf=500, **trees,
        ).fit(x, y - train["q_avg"].to_numpy(), sample_weight=slow),
    }


def normalise(p, ek):
    return p / p.groupby(ek).transform("sum")


def predict(models, df):
    p = pd.DataFrame({"market": df["q_avg"]}, index=df.index)
    for name in EXPERTS:
        if name == "residual":
            p[name] = (df["q_avg"] + models[name].predict(df[FEATURES].to_numpy())).clip(0.005, 0.995)
        else:
            cols = MARKET_FEATURES if name == "recalibrated" else FEATURES
            p[name] = models[name].predict_proba(df[cols].to_numpy())[:, 1]
    return normalise(p, df["ek"])


def stack(past, test, probs):
    """Blend learned from earlier out-of-sample predictions, or a plain average until enough exist."""
    names = list(probs.columns)
    x = logit(probs[names])
    past = past[past["weight"] > 0] if len(past) else past
    if len(past) < C.MIN_TRAIN_ROWS:
        raw = 1 / (1 + np.exp(-x.mean(axis=1)))
    else:
        blend = LogisticRegression(C=0.01, max_iter=500).fit(
            logit(past[[f"p_{n}" for n in names]]).to_numpy(), past["win"].astype(int), sample_weight=past["weight"])
        raw = pd.Series(blend.predict_proba(x.to_numpy())[:, 1], index=probs.index)
    return normalise(raw.to_frame("stacked"), test["ek"])["stacked"]


COLUMNS = ["eid", "sport", "league", "date", "kickoff", "home", "away", "market", "sel", "line", "ek", "q_avg", "q_close",
           "win", "weight", "px_single", "px_multi", "px_best"]


def prepare(df):
    df = df[df["q_avg"].notna()].copy()
    for col in ("px_multi", "px_best"):
        df[col] = df[col].fillna(df["px_single"])
    for col in ("px_single", "px_multi", "px_best"):
        df[col] = df[col].where(df[col] * df["q_avg"] < MAX_PRICE_GAP)
    return df.sort_values(["date", "ek", "sel"], kind="stable").reset_index(drop=True)


def replay(df, first=FIRST_QUARTER):
    """Out-of-sample predictions for one market. Each quarter sees only games dated before it began."""
    quarter = df["date"].dt.to_period("Q")
    done = []
    for q in pd.period_range(first, quarter.max(), freq="Q"):
        test = df[quarter == q]
        train = df[(df["date"] < q.start_time) & df["weight"].notna()]
        if test.empty or len(train) < C.MIN_TRAIN_ROWS:
            continue
        probs = predict(fit(train), test)
        past = pd.concat(done[-STACK_QUARTERS:]) if done else pd.DataFrame()
        probs["stacked"] = stack(past, test, probs)
        done.append(pd.concat([test[COLUMNS], probs.add_prefix("p_")], axis=1))
    return pd.concat(done).reset_index(drop=True)


def selections(pred, track, model, cap):
    bets = B.settle(pred, B.choose(pred, pred[f"p_{model}"], f"px_{track}", cap))
    bets["month"] = bets["date"].dt.to_period("M")
    return bets


def tabulate(pred, track, months):
    """Monthly count, profit, squared profit, then the same for closing-line value, each configs x months."""
    out = np.zeros((6, len(CONFIGS), len(months)))
    pred = pred[pred["weight"].notna()]
    for i in range(0, len(CONFIGS), len(C.EV_THRESHOLDS)):
        model, cap, _ = CONFIGS[i]
        bets = selections(pred, track, model, cap)
        at = months.get_indexer(bets["month"])
        for j, threshold in enumerate(C.EV_THRESHOLDS):
            keep = ((bets["ev"] > threshold) & (at >= 0)).to_numpy()
            pnl, clv = bets["pnl"].to_numpy()[keep], bets["clv"].to_numpy(float)[keep]
            known = np.isfinite(clv)
            clv = np.where(known, clv, 0.0)
            for k, value in enumerate((np.ones(len(pnl)), pnl, pnl ** 2, known.astype(float), clv, clv ** 2)):
                out[k, i + j] = np.bincount(at[keep], value, minlength=len(months))
    return out


def pick_rule(table, m, design):
    """Configuration to use in month m, from months before m only. None means make no selections."""
    objective, half_life, min_t = design
    w = 0.5 ** (np.arange(m - 1, -1, -1) / half_life)

    def total(first):
        return table[first, :, :m] @ w, table[first + 1, :, :m] @ w, np.sqrt(np.maximum(table[first + 2, :, :m] @ w ** 2, 1e-9))

    n, gain, error = total(0)
    if objective == "closing":
        known, value, value_error = total(3)
        if known.max() >= C.MIN_PRIOR_SELECTIONS:  # otherwise this market has no closing prices to learn from
            n, gain, error = known, value, value_error
    allowed = (n >= C.MIN_PRIOR_SELECTIONS) & (gain / error > min_t)
    if not allowed.any():
        return None
    score = gain / error if objective == "reliability" else gain - error
    return int(np.argmax(np.where(allowed, score, -np.inf)))


def pick_design(history, designs):
    """Learning settings with the best risk-adjusted profit so far. history is designs x elapsed months."""
    if history.shape[1] < 12:
        return next(i for i, d in enumerate(designs) if d[1:] == (36, 1.0))
    spread = history.std(axis=1) * np.sqrt(history.shape[1])
    return int(np.argmax(np.where(spread > 0, history.sum(axis=1) / np.maximum(spread, 1e-9), 0.0)))


def learn(tables, months, designs=DESIGNS):
    """Walk month by month. Returns the self-chosen path and the monthly profit of every fixed design."""
    start = months.get_loc(pd.Period(FIRST_MONTH, "M"))
    earned = np.zeros((len(designs), len(months) - start))
    path = []
    for i, m in enumerate(range(start, len(months))):
        rules = [{s: pick_rule(t, m, d) for s, t in tables.items()} for d in designs]
        design = pick_design(earned[:, :i], designs)
        path += [dict(month=str(months[m]), segment=s, design="/".join(map(str, designs[design])), config=c)
                 for s, c in rules[design].items()]
        for d, chosen in enumerate(rules):
            earned[d, i] = sum(tables[s][1, c, m] for s, c in chosen.items() if c is not None)
    return path, earned


def half(dates):
    return dates.dt.year.astype(str) + "H" + np.where(dates.dt.month <= 6, "1", "2")


def trial():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2))
    preds = {}
    for sport, markets in SEGMENTS.items():
        started = time.time()
        df = features.build(sport)
        df = df[df["weight"].notna()]
        for market in markets:
            preds[f"{sport}:{market}"] = replay(prepare(df[df["market"] == market]))
        print(f"{sport}: {time.time() - started:.0f}s", flush=True)
    pd.concat([p.assign(segment=s) for s, p in preds.items()]).to_parquet(OUT / "predictions.parquet", index=False)
    evaluate(preds)


def evaluate(preds=None):
    (OUT / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2))
    if preds is None:
        saved = pd.read_parquet(OUT / "predictions.parquet")
        preds = {s: p.reset_index(drop=True) for s, p in saved.groupby("segment")}
    last = max(p["date"].max() for p in preds.values())
    months = pd.period_range(FIRST_QUARTER[:4] + "-01", last, freq="M")
    bets, paths, designs = [], [], []
    for track in TRACKS:
        tables = {s: tabulate(p, track, months) for s, p in preds.items()}
        for name, objectives in TRIALS.items():
            options = designs_for(objectives)
            path, earned = learn(tables, months, options)
            path = pd.DataFrame(path).assign(track=track, trial=name)
            paths.append(path)
            at = pd.DataFrame(earned.T, index=months[-earned.shape[1]:])
            halves = at.groupby([f"{p.year}H{1 if p.month <= 6 else 2}" for p in at.index]).sum()
            designs.append(halves.T.assign(track=track, trial=name, design=["/".join(map(str, d)) for d in options]))
            for (segment, c), g in path.dropna(subset=["config"]).groupby(["segment", "config"]):
                model, cap, threshold = CONFIGS[int(c)]
                b = selections(preds[segment], track, model, cap)
                b = b[(b["ev"] > threshold) & b["month"].astype(str).isin(set(g["month"]))]
                bets.append(b.assign(segment=segment, track=track, trial=name, model=model, cap=cap, threshold=threshold))
        print(f"{track} scored", flush=True)
    bets = pd.concat(bets, ignore_index=True)
    bets["period"] = half(bets["date"])
    paths = pd.concat(paths, ignore_index=True)
    names = pd.DataFrame(CONFIGS, columns=["model", "cap", "threshold"])
    paths = paths.join(names, on="config")
    paths.to_csv(OUT / "learning_log.csv", index=False)
    pd.concat(designs).to_csv(OUT / "designs.csv", index=False)
    keep = ["trial", "track", "segment", "period", "eid", "league", "date", "home", "away", "market", "sel", "line", "price", "p",
            "ev", "q_avg", "win", "weight", "pnl", "clv", "model", "cap", "threshold"]
    bets[keep].to_csv(OUT / "selections.csv", index=False)
    for track, b in bets.groupby("track"):
        print(f"\n{track}")
        print(b.pivot_table(index="period", columns="trial", values="pnl", aggfunc=["size", "sum"]).round(1).to_string())
    print(bets.groupby(["track", "trial"])["pnl"].agg(["size", "sum", "mean"]).round(4).to_string())
