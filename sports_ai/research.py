"""Chronological research batch: development walk-forward, then a one-time holdout."""
import json
import time

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import features, models

OUT = C.RESULTS / C.EXPERIMENT


def period_of(dates):
    return dates.dt.year.astype(str) + "H" + np.where(dates.dt.month <= 6, "1", "2")


def period_start(period):
    return pd.Timestamp(f"{period[:4]}-{'01' if period[-1] == '1' else '07'}-01")


def calibration(df, probs, segment, period):
    live = df["weight"] > 0
    y = df.loc[live, "win"]
    rows = []
    for model in probs:
        p = probs.loc[live, model].clip(1e-4, 1 - 1e-4)
        rows.append(dict(segment=segment, period=period, model=model, n=len(y), brier=float(((p - y) ** 2).mean()),
                         logloss=float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())))
    return rows


def walk(sport, periods):
    """Yield (segment, period, test rows, probabilities), refitting before every period."""
    df = features.build(sport)
    df = df[df["weight"].notna()]
    df["period"] = period_of(df["date"])
    for market in C.SEGMENTS[sport]:
        seg = df[df["market"] == market].reset_index(drop=True)
        # An event is only usable when every outcome of its market is present.
        seg = seg[seg["q_avg"].notna()].reset_index(drop=True)
        for period in periods:
            test = seg[seg["period"] == period]
            train = seg[seg["date"] < period_start(period)]
            if len(test) == 0 or len(train) < C.MIN_TRAIN_ROWS:
                continue
            yield f"{sport}:{market}", period, test, models.predict(models.fit(train), test)


def period_list(first, last):
    out = [f"{y}H{h}" for y in range(int(first[:4]), int(last[:4]) + 1) for h in (1, 2)]
    return [p for p in out if first <= p <= last]


KEEP = ["eid", "sport", "league", "date", "home", "away", "market", "sel", "line", "price", "p", "ev", "q_avg",
        "win", "weight", "pnl", "clv"]


def tag(bets, segment, track, period, rule):
    out = bets[KEEP].copy()
    out.insert(0, "segment", segment)
    out.insert(1, "track", track)
    out.insert(2, "period", period)
    out["rule"] = json.dumps({k: rule[k] for k in B.KEYS})
    return out


def develop():
    OUT.mkdir(parents=True, exist_ok=True)
    grid, cal, preds, cache = [], [], [], {}
    for sport in C.SEGMENTS:
        started = time.time()
        for segment, period, test, probs in walk(sport, period_list(C.FIRST_PREDICTED_PERIOD, C.LAST_DEVELOPMENT_PERIOD)):
            grid += B.grid(test, probs, segment, period)
            cal += calibration(test, probs, segment, period)
            cache[segment, period] = (test, probs)
            preds.append(pd.concat([test[["eid", "market", "sel", "line", "date"]], probs.add_prefix("p_")], axis=1))
        print(f"{sport}: {time.time() - started:.0f}s", flush=True)
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "development_grid.csv", index=False)
    pd.DataFrame(cal).to_csv(OUT / "development_calibration.csv", index=False)
    pd.concat(preds).to_parquet(OUT / "development_predictions.parquet", index=False)

    selected, choices = [], []
    for (segment, period), (test, probs) in cache.items():
        if period < C.FIRST_SELECTED_PERIOD:
            continue
        for track in ("single", "best"):
            rule = B.select(grid, segment, track, period)
            choices.append(dict(segment=segment, track=track, period=period, **(rule or {"model": "ABSTAIN"})))
            if rule:
                selected.append(tag(B.apply(test, probs, rule, track), segment, track, period, rule))
    pd.DataFrame(choices).to_csv(OUT / "development_choices.csv", index=False)
    bets = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=["track", "period", *KEEP])
    bets.to_csv(OUT / "development_selections.csv", index=False)

    rules = {}
    for segment in sorted(grid["segment"].unique()):
        for track in ("single", "best"):
            rules[f"{segment}|{track}"] = B.select(grid, segment, track, C.HOLDOUT_PERIODS[0])
    (OUT / "rules.json").write_text(json.dumps(rules, indent=2))
    print(bets.groupby(["track", "period"])["pnl"].agg(["size", "sum"]).unstack(0).to_string())
    print(json.dumps(rules, indent=1))


def holdout():
    """Score the frozen rules on the untouched periods. Refuses to run twice."""
    path = OUT / "holdout_selections.csv"
    if path.exists():
        raise SystemExit("Holdout already used for this experiment. Register a new EXPERIMENT id instead.")
    rules = json.loads((OUT / "rules.json").read_text())
    selected, cal, grid = [], [], []
    for sport in C.SEGMENTS:
        for segment, period, test, probs in walk(sport, C.HOLDOUT_PERIODS):
            cal += calibration(test, probs, segment, period)
            grid += B.grid(test, probs, segment, period)
            for track in ("single", "best"):
                rule = rules.get(f"{segment}|{track}")
                if rule:
                    selected.append(tag(B.apply(test, probs, rule, track), segment, track, period, rule))
    bets = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=["track", "period", *KEEP])
    bets.to_csv(path, index=False)
    pd.DataFrame(cal).to_csv(OUT / "holdout_calibration.csv", index=False)
    pd.DataFrame(grid).to_csv(OUT / "holdout_grid_diagnostic.csv", index=False)
    print(bets.groupby(["track", "period", "segment"])["pnl"].agg(["size", "sum"]).to_string())


# ---------------------------------------------------------------- reporting

TRACKS = {
    "single": "Single price: bet365 where recorded, otherwise the bookmaker average (NBA, NHL, NFL)",
    "best": "Best recorded price across bookmakers (needs accounts at all of them)",
}


def fmt(v, kind="f"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return {"f": f"{v:.2f}", "u": f"{v:+.2f}u", "p": f"{100 * v:.2f}%", "i": f"{v:,.0f}"}[kind]


def table(rows, header):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def metric_row(label, bets):
    m = B.metrics(bets)
    return [label, fmt(m["selections"], "i"), m["wins"], m["losses"], m["voids"], fmt(m["hit_rate"], "p"),
            fmt(m["avg_odds"]), fmt(m["stake"], "i"), fmt(m["profit"], "u"), fmt(m["roi"], "p"),
            fmt(m["max_drawdown"]), fmt(m["clv"], "p")]


# Found after the holdout was scored: from the 2025-26 season the source's average NCAA price predicts results far
# better than the bookmakers it averages, so it is not a genuine pregame price. See scripts/check_ncaa_average.py.
INVALID_FROM = {"ncaa:moneyline": pd.Timestamp("2025-07-01")}


def valid(bets):
    return bets[~(bets["date"] >= bets["segment"].map(INVALID_FROM))]


HEAD = ["", "Selections", "Wins", "Losses", "Voids", "Hit rate", "Avg odds", "Stake (u)", "Net profit", "ROI",
        "Max drawdown (u)", "Avg CLV"]


def report():
    dev = pd.read_csv(OUT / "development_selections.csv", parse_dates=["date"])
    hold = pd.read_csv(OUT / "holdout_selections.csv", parse_dates=["date"])
    grid = pd.read_csv(OUT / "development_grid.csv")
    cal = pd.read_csv(OUT / "holdout_calibration.csv")
    rules = json.loads((OUT / "rules.json").read_text())
    configs = grid.groupby(["segment", "track", *B.KEYS]).ngroups
    summary = {"experiment": C.EXPERIMENT, "configurations": configs, "backtests": len(grid), "tracks": {}}
    md = [f"# {C.EXPERIMENT}: walk-forward value models", "",
          f"{configs:,} configurations, {len(grid):,} configuration-period backtests. Fixed one-unit stakes unless stated.",
          "", "- Models: normalised market baseline, Elo/form ratings, regularised logistic, monotonic gradient "
          "boosting, logistic-boosting ensemble.",
          f"- Sports and markets: {', '.join(sorted(grid['segment'].unique()))}.",
          f"- Every model was refitted before each half-year using earlier games only. Predictions start "
          f"{C.FIRST_PREDICTED_PERIOD}; selection starts {C.FIRST_SELECTED_PERIOD}.",
          f"- Holdout {', '.join(C.HOLDOUT_PERIODS)} was scored once with rules frozen on data to "
          f"{C.LAST_DEVELOPMENT_PERIOD}.",
          "- NCAA selections from the 2025-26 season onward are excluded from every total below. This was decided after "
          "the holdout was scored, because the source's average price for those games predicts the result "
          "(`ncaa_average_check.csv`). The original scores are under \"As originally scored\"."]
    for track, label in TRACKS.items():
        scored = hold[hold["track"] == track]
        d, h = valid(dev[dev["track"] == track]), valid(scored)
        md += ["", f"## {label}", "", "### Six-month results, rules chosen from earlier periods only", ""]
        rows = [metric_row(p, x) for p, x in d.groupby("period")]
        rows += [metric_row(f"{p} HOLDOUT", x) for p, x in h.groupby("period")]
        rows += [metric_row("Development total", d), metric_row("Holdout total", h)]
        md.append(table(rows, HEAD))
        md += ["", "### As originally scored, including the invalid NCAA prices (not a valid result)", "",
               table([metric_row(p, x) for p, x in scored.groupby("period")] + [metric_row("Total", scored)], HEAD)]
        md += ["", "### Holdout by segment", "",
               table([metric_row(s, x) for s, x in h.groupby("segment")], HEAD),
               "", "### Holdout monthly profit", "",
               table([[m, len(x), fmt(x["pnl"].sum(), "u")] for m, x in h.groupby(h["date"].dt.strftime("%Y-%m"))],
                     ["Month", "Selections", "Net profit"])]
        boots = {p: B.bootstrap(x) for p, x in h.groupby("period")}
        md += ["", "### Holdout uncertainty (day-level bootstrap)", "",
               table([[p, fmt(b["low"], "u"), fmt(b["high"], "u"), fmt(b["p_profit"], "p"), fmt(b["p_target"], "p")]
                      for p, b in boots.items() if b],
                     ["Period", "5th percentile", "95th percentile", "P(profit)", f"P(at least +{C.TARGET_UNITS:.0f}u)"])]
        k = B.kelly(h) if len(h) else None
        if k:
            md += ["", "### Variable-stake benchmark on holdout (quarter Kelly, 2% cap per selection)", "",
                   f"Bankroll 100u to {k['end_bankroll']:.1f}u, staked {k['staked']:.0f}u, ROI {fmt(k['roi'], 'p')}, "
                   f"maximum drawdown {fmt(k['max_drawdown_pct'], 'p')}, "
                   f"largest daily exposure {k['max_daily_exposure']:.1f}u."]
        g = grid[grid["track"] == track]
        top = g.loc[g["profit"].idxmax()]
        by_period = d.groupby("period")["pnl"].sum()
        md += ["", f"Best retrospective single configuration (not evidence of future profit): {top['segment']} "
               f"{top['model']}, EV > {top['threshold']}, odds <= {top['cap']}, {top['period']}: "
               f"{fmt(top['profit'], 'u')} from {top['n']:,} selections."]
        summary["tracks"][track] = {
            "development": B.metrics(d), "holdout": B.metrics(h),
            "development_by_period": {k: float(v) for k, v in by_period.items()},
            "holdout_by_period": {p: B.metrics(x) for p, x in h.groupby("period")},
            "holdout_as_scored_with_invalid_ncaa": B.metrics(scored),
            "holdout_bootstrap": boots, "kelly_holdout": k,
            "retrospective_best": {k: (v.item() if hasattr(v, "item") else v) for k, v in top.items()},
        }
    md += ["", "## Holdout calibration (lower is better)", "",
           table([[s, p, m, f"{b:.5f}", f"{l:.5f}"] for s, p, m, b, l in
                  cal[["segment", "period", "model", "brier", "logloss"]].itertuples(index=False)],
                 ["Segment", "Period", "Model", "Brier", "Log loss"]),
           "", "## Frozen rules", "",
           table([[k.replace("|", " / "), *( [r["model"], r["threshold"], r["cap"], r["prior_n"], fmt(r["prior_profit"], "u"), f"{r['prior_t']:.2f}"]
                        if r else ["ABSTAIN", "", "", "", "", ""])] for k, r in rules.items()],
                 ["Segment and track", "Model", "Min EV", "Max odds", "Prior selections", "Prior profit", "Prior t"])]
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n".join(md))
