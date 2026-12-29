"""Validate normalised data for every sport and write results/data_audit.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sports_ai import config as C  # noqa: E402
from sports_ai import features  # noqa: E402

pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
rows = []
for sport in sys.argv[1:] or C.SEGMENTS:
    started = time.time()
    df = features.build(sport)
    for market, m in df.groupby("market"):
        live = m[m["weight"] > 0]
        flat = lambda col: float((live["weight"] * (live["win"] * live[col] - 1)).sum() / max(live[col].notna().sum(), 1))
        rows.append(dict(
            sport=sport, market=market, events=m["eid"].nunique(), first=m["date"].min().date(), last=m["date"].max().date(),
            unsettled=int(m["weight"].isna().sum()), duplicates=int(m.duplicated(["eid", "market", "sel"]).sum()),
            mean_win=round(live["win"].mean(), 4), mean_q=round(live["q_avg"].mean(), 4),
            has_b365=round(m["px_b365"].notna().mean(), 3), has_max=round(m["px_max"].notna().mean(), 3),
            has_pin=round(m["q_pin"].notna().mean(), 3), has_close=round(m["q_close"].notna().mean(), 3),
            best_overround=round((1 / m["px_best"]).groupby(m["ek"]).sum(min_count=2).median(), 4),
            flat_roi_single=round(flat("px_single"), 4), flat_roi_best=round(flat("px_best"), 4),
            nan_features=int(np.isnan(m.filter(like="f_").to_numpy(float)).sum()),
        ))
    print(f"{sport} {time.time() - started:.0f}s", flush=True)
audit = pd.DataFrame(rows)
C.RESULTS.mkdir(exist_ok=True)
audit.to_csv(C.RESULTS / "data_audit.csv", index=False)
print(audit.T.to_string())
