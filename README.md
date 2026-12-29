# Sports prediction research and paper engine

Tests whether free public data supports profitable sports selections, and paper-trades any rule that survives testing.
It cannot place bets. Requirements come from [Instructions.md](Instructions.md).

Results: [self-learning engine, EXP-004](results/EXP-004/REPORT.md) and
[first experiment, EXP-003](results/EXP-003/REPORT.md)

The +250u target was not reached in any half-year from 2018 to 2026, by any of the four self-learning designs. The
highest was +224.41u (2021H1), which needed the best price recorded anywhere for every selection. The design the paper
engine uses averaged +13.65u per half-year at a single bookmaker's price and lost 3.83u and 4.20u in the two halves of
2026. Tennis made +214.05u of its +245.68u total but has no free upcoming prices, so the paper engine cannot select it.
The football and NFL markets it does cover made about +32u in total over the nine years.

## Running it

Install Python 3.11 or newer first. The first run installs the packages.

- macOS: open Terminal in this folder and type `bash start.sh`.
- Windows: double-click `start.bat`, or type `bash start.sh` in Git Bash.

Both show the same menu. To skip it, add a word, for example `bash start.sh run` or `start.bat run`.

| Menu | Word | What it does |
|---|---|---|
| 1 | `run` | Updates data, settles picks, learns and looks for new picks. Use this one day to day |
| 2 | `download` | Downloads all the free data |
| 3 | `trial` | Repeats the whole EXP-004 trial. Slow, and replaces the files in `results/EXP-004` |
| 4 | `rescore` | Rebuilds the EXP-004 report from the last full trial on this computer |
| 5 | `test` | Runs the tests |

Shortcuts for 1 and 2: `run.command` and `download.command` on macOS, `run.bat` and `download.bat` on Windows.

This project is isolated. It does not read or write `~/sports-analytics` or its databases.

## Commands

Prefix each with the virtual environment's Python.

| Command | Purpose |
|---|---|
| `-m sports_ai download` | Fetch and cache all free data |
| `scripts/audit_data.py` | Validate the data, writes `results/data_audit.csv` |
| `-m sports_ai develop` | EXP-003 walk-forward; overwrites its saved development results |
| `-m sports_ai holdout` | Score frozen EXP-003 rules once; refuses a second run |
| `-m sports_ai report` | Rebuild the EXP-003 report |
| `-m sports_ai trial` | EXP-004: replay history with results hidden, then score every design |
| `-m sports_ai evaluate` | EXP-004: rescore the saved predictions without retraining |
| `-m sports_ai run` | One paper cycle: refresh, settle, learn, select, notify, report |
| `-m pytest` | Tests |

## Paper engine

- Live fixtures come from football-data.co.uk (football) and nflverse (NFL). Other sports are research-only because
  their free sources do not publish upcoming prices.
- It learns from results: the models are refitted each quarter and the rule for each market is chosen again each month,
  using earlier months only. Each month's rules are saved in `state/learning/`. Learning does not guarantee improvement.
- A market with no rule that has made money so far, or with stale data, produces no selection.
- State is in `state/`: `paper.sqlite3`, `report.txt`, `weekly/` and `learning/`. Set `SPORTS_AI_STATE` to move it.
- It starts from `seed.parquet` and `tables.npz` in `results/EXP-004/`, so keep both files.
- For Discord, set `SPORTS_AI_DISCORD_WEBHOOK`. Never commit the URL.
- Files refresh at most every six hours, and no source needs a key or credits.
- Schedule `-m sports_ai run` a few times a day with launchd or Task Scheduler. Nothing is scheduled automatically.

## Starting another experiment

Add new designs to `TRIALS` in [sports_ai/learning.py](sports_ai/learning.py), so that every attempt stays in the report.
All games up to December 2026 have now been scored, so only future paper results can independently confirm a design.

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
