# Sports prediction research and paper engine

Tests whether free public data supports profitable sports selections, and paper-trades any rule that survives testing.
It cannot place bets. Requirements come from [Instructions.md](Instructions.md).

Results: [results/EXP-003/REPORT.md](results/EXP-003/REPORT.md)

The +250u target was not reached on the 2026 holdout. At a single bookmaker's price the frozen rules made +6.54u in
2026H1 and +8.64u in 2026H2, which is not distinguishable from luck.

## Setup

macOS (Python 3.11 or newer): double-click `run.command` or `download.command`. The first run installs the packages
into `.venv-mac`. If macOS blocks the file, run `bash run.command` in Terminal from this folder.

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then double-click `run.bat` or `download.bat`.

This project is isolated. It does not read or write `~/sports-analytics` or its databases.

## Commands

Prefix each with the virtual environment's Python.

| Command | Purpose |
|---|---|
| `-m sports_ai download` | Fetch and cache all free data |
| `scripts/audit_data.py` | Validate the data, writes `results/data_audit.csv` |
| `-m sports_ai develop` | Walk-forward experiment and rule freezing |
| `-m sports_ai holdout` | Score frozen rules once; refuses a second run |
| `-m sports_ai report` | Rebuild the experiment report |
| `-m sports_ai run` | One paper cycle: refresh, settle, select, notify, report |
| `-m pytest` | Tests |

## Paper engine

- Live fixtures come from football-data.co.uk (football) and nflverse (NFL). Other sports are research-only because
  their free sources do not publish upcoming prices.
- Only segments with a frozen rule can produce selections. With none, or with stale data, it records no selection.
- State is in `state/`: `paper.sqlite3`, `report.txt`, `weekly/` and model checkpoints. Set `SPORTS_AI_STATE` to move it.
- For Discord, set `SPORTS_AI_DISCORD_WEBHOOK`. Never commit the URL.
- Files refresh at most every six hours, and no source needs a key or credits.
- Schedule `-m sports_ai run` a few times a day with launchd or Task Scheduler. Nothing is scheduled automatically.

## Starting another experiment

Change `EXPERIMENT` in [sports_ai/config.py](sports_ai/config.py) before changing models, thresholds or periods. The
2026 holdout is used once EXP-003 is scored, so a later experiment needs new data for independent validation.

## Data limits

- Football prices are the earlier, pre-closing prices, collected on Friday and Tuesday afternoons.
- Tennis, NBA, NHL and NCAA prices are closing or last-recorded prices. The time of the NFL prices is not recorded.
  Achieving these prices in practice is not guaranteed.
- NCAA average prices from the 2025-26 season appear to contain information from after tip-off. They are excluded from
  the reported totals; `scripts/check_ncaa_average.py` shows the evidence. NBA and NHL averages come from the same
  source and cannot be checked this way, but neither sport has an active rule.
- NBA, NHL and NFL have only an average or single unnamed price in these sources.
- Player props and same-game multis are not modelled, because no free historical prices were found in these sources.
- AFL and the Australian books other than bet365 and Ladbrokes are not covered.
