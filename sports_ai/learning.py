"""EXP-004: self-learning engine, replayed through history with every result hidden until after its prediction.

Three things are relearned as results arrive:
  1. the probability models, refitted every quarter;
  2. a stacked blend, trained only on the models' own earlier out-of-sample predictions;
  3. the betting rule for each market, and the learning settings that choose it, updated every month.
"""
import hashlib
import json
import time

import joblib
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
LIVE_TRIAL = "T2 total profit"  # chosen after seeing all four trials, so its past results flatter it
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


def predict_rows(models, test, past):
    probs = predict(models, test)
    probs["stacked"] = stack(past, test, probs)
    return pd.concat([test[COLUMNS], probs.add_prefix("p_")], axis=1)


def replay(df, first=FIRST_QUARTER, last=None, done=()):
    """Out-of-sample predictions for one market. Each quarter sees only games dated before it began."""
    quarter = df["date"].dt.to_period("Q")
    done = list(done)
    for q in pd.period_range(first, last or quarter.max(), freq="Q"):
        test = df[quarter == q]
        train = df[(df["date"] < q.start_time) & df["weight"].notna()]
        if test.empty or len(train) < C.MIN_TRAIN_ROWS:
            continue
        past = pd.concat(done[-STACK_QUARTERS:]) if done else pd.DataFrame()
        done.append(predict_rows(fit(train), test, past))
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
    bets, paths, designs, ceiling = [], [], [], []
    for track in TRACKS:
        tables = {s: tabulate(p, track, months) for s, p in preds.items()}
        if track == "single":
            save_seed(preds, tables, months)
        ceiling.append(hindsight(tables, months).assign(track=track))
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
    bets[keep].to_parquet(OUT / "selections.parquet", index=False)
    pd.concat(ceiling).to_csv(OUT / "hindsight.csv", index=False)
    report()


def hindsight(tables, months):
    """Profit if the best fixed rule per market had been known in advance. Impossible in practice; an upper bound."""
    start = months.get_loc(pd.Period(FIRST_MONTH, "M"))
    label = np.array([f"{p.year}H{1 if p.month <= 6 else 2}" for p in months[start:]])
    rows = []
    profit = {s: t[1][:, start:] for s, t in tables.items()}
    fixed = sum(p[p.sum(axis=1).argmax()] for p in profit.values())
    for h in np.unique(label):
        each = sum(max(p[:, label == h].sum(axis=1).max(), 0.0) for p in profit.values())
        rows.append(dict(period=h, best_fixed_rules=fixed[label == h].sum(), best_rules_for_that_half=each))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- live use

def live_segments(sports=("soccer", "nfl")):
    return [f"{s}:{m}" for s in sports for m in SEGMENTS.get(s, ())]


def save_seed(preds, tables, months):
    """What the paper engine needs to carry on learning without repeating the whole replay."""
    segments = [s for s in live_segments() if s in preds]
    if not segments:
        return
    last = max(preds[s]["date"].max() for s in segments).to_period("Q") - 1  # the final quarter may be incomplete
    recent = []
    for s in segments:
        q = preds[s]["date"].dt.to_period("Q")
        used = np.unique(q[q <= last])[-STACK_QUARTERS:]  # NFL has no games in some quarters
        recent.append(preds[s][q.isin(used)].assign(segment=s))
    pd.concat(recent).to_parquet(OUT / "seed.parquet", index=False)
    n = months.get_loc(last.asfreq("M", "end")) + 1
    np.savez_compressed(OUT / "tables.npz", **{s: tables[s][:, :, :n] for s in segments})


def quarter_models(segment, quarter, train):
    path = C.STATE / "learning" / f"{segment.replace(':', '-')}.joblib"
    if path.exists():
        saved = joblib.load(path)
        if saved["quarter"] == str(quarter):
            return saved["models"]
    models = fit(train)
    joblib.dump({"quarter": str(quarter), "models": models}, path)
    return models


def add_late_results(known, df):
    """Fill in results that arrived after a quarter was saved. Its predictions stay as they were made."""
    late = known[["eid", "sel"]].merge(df[["eid", "sel", "win", "weight", "q_close"]], on=["eid", "sel"], how="left")
    late.index = known.index
    known = known.copy()
    for col in ("win", "weight", "q_close"):
        known[col] = known[col].fillna(late[col])
    return known


def live(frames, today, track="single"):
    """Learn from every settled result so far. Returns (version, rules by segment, predictions by segment)."""
    folder = C.STATE / "learning"
    folder.mkdir(parents=True, exist_ok=True)
    quarter, month = pd.Timestamp(today).to_period("Q"), pd.Timestamp(today).to_period("M")
    months = pd.period_range(FIRST_QUARTER[:4] + "-01", month, freq="M")
    seed, base = pd.read_parquet(OUT / "seed.parquet"), np.load(OUT / "tables.npz")
    tables, preds = {}, {}
    for segment in live_segments(frames):
        sport, market = segment.split(":")
        df = prepare(frames[sport][frames[sport]["market"] == market])
        path = folder / f"{segment.replace(':', '-')}.parquet"
        known = pd.read_parquet(path) if path.exists() else seed[seed["segment"] == segment].drop(columns="segment")
        known = add_late_results(known, df)
        by_quarter = [g for _, g in known.groupby(known["date"].dt.to_period("Q"))]
        past = replay(df, known["date"].max().to_period("Q") + 1, quarter - 1, by_quarter)
        past.to_parquet(path, index=False)
        train = df[(df["date"] < quarter.start_time) & df["weight"].notna()]
        test = df[df["date"] >= quarter.start_time]
        recent = pd.concat([g for _, g in past.groupby(past["date"].dt.to_period("Q"))][-STACK_QUARTERS:])
        now = predict_rows(quarter_models(segment, quarter, train), test, recent) if len(test) else past.iloc[:0]
        done = base[segment].shape[2]
        table = tabulate(pd.concat([past, now]).reset_index(drop=True), track, months)
        table[:, :, :done] = base[segment]
        tables[segment], preds[segment] = table, now.reset_index(drop=True)
    path, _ = learn(tables, months, designs_for(TRIALS[LIVE_TRIAL]))
    rules = {r["segment"]: dict(zip(("model", "cap", "threshold"), CONFIGS[r["config"]]), learned_by=r["design"])
             for r in path if r["month"] == str(month) and r["config"] is not None}
    text = json.dumps(rules, sort_keys=True)
    version = f"{EXPERIMENT}-{month}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    (folder / f"rules-{month}.json").write_text(json.dumps(dict(version=version, rules=rules), indent=2))
    return version, rules, preds


# ---------------------------------------------------------------- reporting

def report():
    from .research import HEAD, fmt, metric_row, table

    bets = pd.read_parquet(OUT / "selections.parquet")
    ceiling = pd.read_csv(OUT / "hindsight.csv")
    target = C.TARGET_UNITS
    totals = bets.groupby(["trial", "track", "period"])["pnl"].sum()
    hits = totals[totals >= target]
    top = totals.idxmax()
    verdict = (f"The +{target:.0f}u target was reached in {len(hits)} of {len(totals)} scored half-years." if len(hits) else
               f"The +{target:.0f}u target was not reached in any half-year by any trial at any price level.")
    configs = len(CONFIGS) * bets["segment"].nunique()
    md = [f"# {EXPERIMENT}: self-learning engine", "",
          f"**{verdict}** The highest was {totals.max():+.2f}u ({top[0]}, {top[1]}, {top[2]}).", "",
          "All stakes are one unit. Every prediction used only games from before its quarter, and every rule only results "
          "from before its month.", "",
          f"- {len(TRIALS)} engine designs, each scored at {len(TRACKS)} price levels, choosing among {configs:,} rules "
          "per price level. All are shown below.",
          "- T2 to T4 were designed after seeing T1, and 2026 had already been scored in EXP-003. No period here is an "
          "independent test. Only future paper results are.",
          f"- The paper engine uses {LIVE_TRIAL}, chosen after seeing these results, so its past profit is flattering.",
          "", "## All trials: profit by half-year"]
    for track, label in TRACKS.items():
        b = bets[bets["track"] == track]
        p = b.pivot_table(index="period", columns="trial", values="pnl", aggfunc="sum").reindex(columns=list(TRIALS)).fillna(0)
        c = ceiling[ceiling["track"] == track].set_index("period")
        rows = [[h, *(fmt(v, "u") for v in r), fmt(c.loc[h, "best_fixed_rules"], "u"),
                 fmt(c.loc[h, "best_rules_for_that_half"], "u")] for h, r in zip(p.index, p.to_numpy())]
        rows.append(["Average", *(fmt(v, "u") for v in p.mean()), fmt(c["best_fixed_rules"].mean(), "u"),
                     fmt(c["best_rules_for_that_half"].mean(), "u")])
        md += ["", f"### {label}", "", table(rows, ["", *TRIALS, "Hindsight: best fixed rules", "Hindsight: best rules that half"])]
    md += ["", "The two hindsight columns pick rules after seeing the results. They cannot be achieved and are not evidence "
           "of future profit.", "", "## Totals, 2018 to 2026", "",
           table([metric_row(f"{t} / {k}", x) for (k, t), x in bets.groupby(["track", "trial"])], HEAD)]
    mine = bets[bets["trial"] == LIVE_TRIAL]
    for track, label in TRACKS.items():
        b = mine[mine["track"] == track]
        late = b[b["date"] >= "2026-01-01"]
        md += ["", f"## {LIVE_TRIAL} in detail: {label}", "", table([metric_row(h, x) for h, x in b.groupby("period")], HEAD),
               "", "### By market", "", table([metric_row(s, x) for s, x in b.groupby("segment")], HEAD),
               "", "### 2026 by month", "", table([metric_row(m, x) for m, x in late.groupby(late["date"].dt.strftime("%Y-%m"))], HEAD)]
        boots = [(h, B.bootstrap(x)) for h, x in late.groupby("period")]
        md += ["", "### 2026 uncertainty (resampling whole days)", "",
               table([[h, fmt(x["low"], "u"), fmt(x["high"], "u"), fmt(x["p_profit"], "p"), fmt(x["p_target"], "p")] for h, x in boots if x],
                     ["Period", "5th percentile", "95th percentile", "P(profit)", f"P(at least +{target:.0f}u)"])]
        if len(late):
            k = B.kelly(late)
            md += ["", f"Variable stakes in 2026 (quarter Kelly, 2% cap): bankroll 100u to {k['end_bankroll']:.1f}u, staked "
                   f"{k['staked']:.0f}u, ROI {fmt(k['roi'], 'p')}, maximum drawdown {fmt(k['max_drawdown_pct'], 'p')}, largest "
                   f"daily exposure {k['max_daily_exposure']:.1f}u. This does not count towards the target."]
    preds = pd.read_parquet(OUT / "predictions.parquet")
    preds = preds[(preds["weight"] > 0) & (preds["date"] >= FIRST_MONTH)]
    rows = []
    for s, x in preds.groupby("segment"):
        loss = [-np.log(np.where(x["win"] == 1, x[f"p_{m}"], 1 - x[f"p_{m}"]).clip(1e-4)).mean() for m in MODELS]
        rows.append([s, *(f"{v:.5f}" for v in loss)])
    md += ["", "## Prediction error since 2018 (log loss, lower is better)", "", table(rows, ["", *MODELS])]
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
