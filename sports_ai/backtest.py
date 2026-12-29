"""Selection rules, settlement arithmetic and performance metrics."""
import numpy as np
import pandas as pd

from . import config as C


def choose(df, prob, price_col, cap):
    """Best positive-EV candidate per event, subject to an odds cap."""
    price = df[price_col]
    d = pd.DataFrame({"ek": df["ek"], "ev": prob * price - 1, "p": prob, "price": price})
    d = d[(d["price"] <= cap) & (d["ev"] > 0)]
    d = d.loc[d.groupby("ek")["ev"].idxmax()].sort_index()
    return d


def settle(df, picks):
    out = df.loc[picks.index].copy()
    out[["ev", "p", "price"]] = picks[["ev", "p", "price"]]
    out["pnl"] = out["weight"] * (out["win"] * out["price"] - 1)
    out["clv"] = out["price"] * out["q_close"] - 1
    return out


def drawdown(daily):
    if len(daily) == 0:
        return 0.0
    curve = np.concatenate([[0.0], np.cumsum(np.asarray(daily, float))])
    return float((np.maximum.accumulate(curve) - curve).max())


def metrics(bets):
    n = len(bets)
    if n == 0:
        return dict(selections=0, wins=0, losses=0, voids=0, hit_rate=None, avg_odds=None, stake=0.0,
                    profit=0.0, roi=None, max_drawdown=0.0, clv=None)
    live = bets[bets["weight"] > 0]
    wins = int((live["win"] == 1).sum())
    profit = float(bets["pnl"].sum())
    return dict(
        selections=n, wins=wins, losses=len(live) - wins, voids=n - len(live),
        hit_rate=wins / max(len(live), 1), avg_odds=float(bets["price"].mean()), stake=float(n),
        profit=profit, roi=profit / n, max_drawdown=drawdown(bets.groupby("date")["pnl"].sum()),
        clv=float(bets["clv"].mean()) if bets["clv"].notna().any() else None,
    )


def grid(df, probs, segment, period):
    """Every configuration on one segment and period."""
    out = []
    for track in ("single", "best"):
        price_col = f"px_{track}"
        if df[price_col].notna().sum() == 0:
            continue
        for model in probs:
            for cap in C.ODDS_CAPS:
                bets = settle(df, choose(df, probs[model], price_col, cap))
                for thr in C.EV_THRESHOLDS:
                    b = bets[bets["ev"] > thr]
                    out.append(dict(
                        segment=segment, track=track, model=model, cap=cap, threshold=thr, period=period,
                        n=len(b), wins=int(((b["win"] == 1) & (b["weight"] > 0)).sum()),
                        voids=int((b["weight"] == 0).sum()), profit=b["pnl"].sum(), sumsq=(b["pnl"] ** 2).sum(),
                    ))
    return out


KEYS = ["model", "cap", "threshold"]


def select(grid_df, segment, track, before):
    """Best configuration using only periods before `before`, or None to abstain."""
    g = grid_df[(grid_df["segment"] == segment) & (grid_df["track"] == track) & (grid_df["period"] < before)]
    if g.empty:
        return None
    s = g.groupby(KEYS)[["n", "profit", "sumsq"]].sum()
    s = s[s["n"] >= C.MIN_PRIOR_SELECTIONS]
    if s.empty:
        return None
    var = (s["sumsq"] - s["profit"] ** 2 / s["n"]).clip(lower=1e-9)
    t = s["profit"] / np.sqrt(var)
    if t.max() < C.MIN_PRIOR_T:
        return None
    best = t.idxmax()
    return dict(zip(KEYS, best), prior_n=int(s.loc[best, "n"]), prior_profit=float(s.loc[best, "profit"]),
                prior_t=float(t.max()))


def apply(df, probs, rule, track):
    bets = settle(df, choose(df, probs[rule["model"]], f"px_{track}", rule["cap"]))
    return bets[bets["ev"] > rule["threshold"]]


def bootstrap(bets, reps=5000, seed=11):
    """90% interval and probability of profit, resampling whole days."""
    daily = bets.groupby("date")["pnl"].sum().to_numpy()
    if len(daily) < 2:
        return None
    rng = np.random.default_rng(seed)
    totals = rng.choice(daily, (reps, len(daily))).sum(axis=1)
    return dict(low=float(np.quantile(totals, 0.05)), high=float(np.quantile(totals, 0.95)),
                p_profit=float((totals > 0).mean()), p_target=float((totals >= C.TARGET_UNITS).mean()))


def kelly(bets, bankroll=100.0, fraction=0.25, cap=0.02, day_cap=0.25):
    """Fractional Kelly benchmark, sized from the bankroll at the start of each day."""
    start = peak = bankroll
    worst = staked = max_exposure = 0.0
    for _, day in bets.groupby("date"):
        f = np.minimum(fraction * day["ev"] / (day["price"] - 1), cap)
        f = f * min(1.0, day_cap / f.sum()) if f.sum() > 0 else f
        stakes = f * bankroll
        staked += stakes.sum()
        max_exposure = max(max_exposure, stakes.sum())
        bankroll += (stakes * day["pnl"]).sum()
        peak = max(peak, bankroll)
        worst = max(worst, 1 - bankroll / peak)
    return dict(start_bankroll=start, end_bankroll=bankroll, profit=bankroll - start, staked=staked,
                roi=(bankroll - start) / staked if staked else None, max_drawdown_pct=worst,
                max_daily_exposure=max_exposure)
