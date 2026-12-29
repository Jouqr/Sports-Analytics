# SPORTS PREDICTION AI — COMPLETE PROJECT HANDOVER

## 1. Primary objective

Develop a statistically validated sports prediction AI capable of generating **over +250 units of simulated net profit within six months**.

The objective is long-term, sustainable profitability, not simply prediction accuracy or achieving a favourable result through historical overfitting.

The user has authorised extensive changes to the research engine, including rebuilding it from scratch if necessary.

## 2. Research instructions

- Conduct actual computational experiments rather than repeatedly describing proposed experiments.
- Train, test, reset, modify and retrain models.
- Use historical data to simulate six-month performance.
- Explore different model architectures, sports, markets and selection criteria.
- Expand into additional sports when sufficient reliable historical data is available.
- Preserve every meaningful experimental result.
- Do not fabricate odds, statistics, predictions or profitability.
- Do not treat a retrospectively optimised model as independently validated.
- Do not stop after calculating prediction accuracy. Calculate simulated net profit.
- Keep research expenditure at $0.
- Conduct paper trials only.
- Save research progress and code regularly so another AI can resume development.
- The user prefers actual results over repeated planning messages.
- Do not guarantee profitability or artificially manufacture the +250u result.

## 3. Performance target

Primary target: +250 units of net profit over six months.

Equivalent benchmarks:

- Monthly average: +41.67u.
- Weekly average: approximately +9.62u.
- Daily average: approximately +1.37u.

A previous V3 protocol used a stricter target of +50u every month.

The original fixed one-unit rule is no longer mandatory. Alternative simulated staking methods may be researched, but results must also be reported against a fixed one-unit benchmark. Increasing stake sizes alone must not be treated as an improvement in predictive performance.

Report exposure, starting simulated bankroll, drawdown and ROI for variable-stake experiments.

## 4. User's computer and existing environment

- MacBook Air M2, Apple Silicon ARM64.
- macOS.
- Homebrew installed.
- Python 3.13.18.
- pip 26.2.2.
- Git installed.
- PostgreSQL 19 installed.
- Existing Python virtual environment.
- Existing project directory: `~/sports-analytics`
- Python executable: `~/sports-analytics/.venv/bin/python`

Existing application data directory:

`~/Library/Application Support/sports-analytics`

The current live collector and research workers must not be disrupted while developing the replacement model.

## 5. Sports and markets

Original sports:

- NBA
- NFL
- AFL

Expanded historical research:

- NBA
- NFL
- NHL
- NCAA basketball

Other sports may be introduced when sufficient data is available.

Markets of interest:

- Head-to-head/moneyline.
- Spreads and handicaps.
- Game totals.
- Team totals.
- Player points.
- Player rebounds.
- Player assists.
- Other player propositions.
- Same-game multis.

Same-game multis require properly modelled joint probabilities and actual historical combined prices before profitability can be validated. Do not assume independent outcomes for correlated selections.

## 6. Bookmakers

Preferred bookmakers for the existing system:

- Sportsbet
- TAB
- bet365
- Ladbrokes
- Dabble

Neds was previously removed from the preferred list.

Historical datasets may contain additional bookmakers.

Differentiate historical average odds, best available prices, individual bookmaker prices and prices demonstrably available before a selection was generated.

## 7. Raw historical datasets — ALREADY OBTAINED

The user downloaded and uploaded the historical data. Do not ask them to download everything again without first inspecting the available files.

Files:

- `games.csv`
- `games.parquet`
- `closing_odds.csv`
- `closing_odds.parquet`
- `data_dictionary.csv`
- `data_dictionary.parquet`
- `sports-training-data.zip`

The ZIP contains:

- `sports-training-data/nflverse`
- `sports-training-data/nba6/nba_schedule_2017.parquet`
- `sports-training-data/nba6/nba_schedule_2018.parquet`
- `sports-training-data/nba6/nba_schedule_2019.parquet`
- `sports-training-data/nba6/nba_schedule_2020.parquet`
- `sports-training-data/nba6/nba_schedule_2021.parquet`
- `sports-training-data/nba6/nba_schedule_2022.parquet`
- `sports-training-data/nba6/nba_schedule_2023.parquet`
- `sports-training-data/nba6/nba_schedule_2024.parquet`
- `sports-training-data/nba6/nba_schedule_2025.parquet`
- `sports-training-data/nba6/nba_schedule_2026.parquet`

Previously reported dataset inventory:

| League | Games | Coverage |
|---|---:|---|
| NBA | 37,902 | 1998–2026 |
| NHL | 37,295 | 1998–2026 |
| NCAA basketball | 103,048 | 2008–2026 |
| NFL | 7,548 | 1999–2027 |
| Total | 185,793 | Combined |

Previously reported individual bookmaker odds records: 221,010.

Previously reported bookmaker count: 28.

Bookmaker-level odds coverage reported by the latest audit:

- NCAA: 220,000 records.
- NBA: 1,010 records.
- NHL: 0 records.
- bet365: 35,350 records across the archive.

Recheck these reported counts directly from the files before relying on them.

NFL future fixtures must be excluded from historical settlement calculations.

Some games have missing prices. They can potentially contribute to team-strength training but cannot contribute to simulated profitability without valid historical odds.

Historical closing prices are not necessarily prices available at an earlier prediction timestamp.

## 8. Original public data sources

NFL:

https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv

NBA schedules:

https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_schedules

NBA, NHL and college basketball historical results and odds:

https://www.kaggle.com/datasets/archangel0x01/nba-nhl-and-college-basketball-results-and-odds

Additional potential sources:

- https://github.com/sportsdataverse/sportsdataverse-data
- https://api.squiggle.com.au/
- https://www.football-data.co.uk/data.php
- https://www.tennis-data.co.uk/
- https://www.retrosheet.org/

The user's Mac successfully downloaded the NFL file and all ten NBA schedule files.

Some previous ChatGPT execution environments could not download external files directly. The uploaded files resolve that particular dependency.

## 9. Previous Astra research files

The user previously uploaded or downloaded the following:

- `paper_trials_29dec.zip`
- `reset_trials.zip`
- `sports_v23.py`
- `sports-review-advija3s.zip`
- `sports_build_review.txt`
- `sports_build_review_20261228T024131027524Z.zip`

Original six-month study files:

- `grid.csv`
- `input_hashes.txt`
- `model.py`
- `README.txt`
- `replay.py`
- `test.csv`

Some uploaded copies have `(1)` or `(2)` appended to their filenames.

Inspect these files before unnecessarily rebuilding existing functionality.

## 10. Previous reported profitability records

| Experiment | Reported best result |
|---|---:|
| Original six-month study | +28.07u |
| Reset trials | +48.45u |
| Independent paper-trial experiment | +65.34u |
| NBA odds-movement experiment | +12.37u |
| Latest GPT-6.2 profitability batch | +13.86u |
| Desired target | +250u |

The +65.34u result is the highest previously reported result, but it has not been established as independently validated, executable future profitability.

Do not confuse the best retrospectively selected result with the performance of a model selected before the test period.

## 11. Audit of the original six-month study

The original README described 1,050 settings across eight periods, equivalent to 8,400 records.

However, the supplied grid and replay code showed:

- 840 configurations.
- Eight historical periods.
- 6,720 actual grid records.
- Historical years 2017–2024.
- 196 configurations with positive cumulative profit.
- No configuration profitable in every period.

Best cumulative configuration:

- Rule 149.
- Approximately +20.57u across eight periods.
- Worst period approximately −2.08u.
- Best period approximately +6.91u.

Best individual six-month result:

- Rule 482.
- NFL blended model.
- Market weight: 0.5.
- Minimum probability: 0.5.
- No positive EV threshold.
- Selections: 223.
- Wins: 170.
- Hit rate: 76.23%.
- Profit: +28.0716u.

Previously selected holdout model:

- Rule 438.
- Selections: 17.
- Wins: 10.
- Losses: 7.
- Profit: −4.747692u.

The original study did not establish a robust +250u model.

Original study methodology:

- Team-strength Elo.
- Online logistic regression.
- Historical margin and form features.
- Adaptive probability blends.
- Normalised market-implied probabilities.
- Minimum probability filters.
- Expected-value filters.
- Chronological replay.
- One-unit fixed stakes.
- Team-level markets.

Original README reported approximately 8,413 NBA and 1,778 NFL games with usable prices.

Player props and same-game multis were not validated in that study.

## 12. GPT-6.2 Experiment 001

Actual initial modelling batch was reported as completed.

Files:

- `research_baseline.py`
- `baseline_metrics.csv`
- `baseline_predictions.csv`

Reported experimental scope:

- 180,450 historical prediction records.
- 180 evaluation runs.
- 15 configurations per league.
- Three Elo learning rates.
- Five combinations of team-strength and market-implied probabilities.

January–June 2026 accuracy:

| League | Market baseline | Elo | Combined |
|---|---:|---:|---:|
| NBA | 70.35% | 70.11% | 70.83% |
| NCAA | 69.24% | 65.84% | 68.81% |
| NFL | 68.97% | 65.52% | 62.07% |

The combined NBA model marginally improved classification accuracy but had worse probability calibration than the market baseline.

NCAA and NFL combined models underperformed the market baseline.

NHL was excluded because the initial implementation did not resolve its market/outcome compatibility.

This experiment measured accuracy and calibration, not simulated profit.

## 13. GPT-6.2 Experiment 002

Files:

- `profit_audit.py`
- `profit_audit.csv`

Reported completed testing:

- 300 configurations.
- Four six-month periods.
- 1,200 backtests.
- Existing Elo predictions.
- Historical average prices.
- Fixed one-unit stakes.
- Varying probability thresholds.

Best retrospectively selected six-month result:

- Profit: +13.86u.
- Selections: 882.
- Wins: 496.
- Losses: 386.
- Hit rate: 56.24%.
- ROI: 1.57%.
- Maximum drawdown: 18.87u.

Chronologically selected configuration:

| Period | Profit |
|---|---:|
| 2023 | +2.37u |
| 2024 | +0.19u |
| 2025 | +3.11u |
| 2026 | −16.29u |

The configuration failed the 2026 validation period.

Do not deploy it as a proven profitable model.

This batch did not train a genuinely new architecture. It primarily evaluated profitability using previously generated Elo predictions.

The latest subsequent work audited bookmaker-level data but did not complete another profitability backtest.

## 14. Existing production and research system

Current Mac project:

`~/sports-analytics`

Existing launchd jobs:

- `com.ishan.sports-analytics`
- `com.ishan.sports-analytics-v301`
- `com.ishan.sports-review-local`

Original collector:

- Scheduled hourly.
- Previously verified successful process exits.
- Existing Discord integration.
- Collects historical and current market observations.
- Performs paper scans.
- Attempts automatic settlement.
- Produces trial reports.

V3.0.1 research worker:

- Scheduled every 15 minutes while logged in and awake.
- Separate offline research worker.
- Does not request provider data.
- Does not send Discord notifications.
- Does not execute betting actions.
- Does not write to V2.

V3 directory:

`~/Library/Application Support/sports-analytics/v3-01`

Files:

- `v3_lab.py`
- `appearances.csv`
- `teams.csv`
- `archive-cache.json`
- `forward.sqlite3`
- `protocol.json`
- `replay.csv`
- `strategies.csv`
- `summary.txt`
- `index.html`
- `worker.log`
- `error.log`
- `worker.lock`

Previous V3 protocol:

- January 1–June 30, 2027, Melbourne time.
- One unit per selection.
- +50u monthly target.
- No automatic promotion.
- Monitoring gaps exceeding one hour could disqualify a month.

The V3 worker is not the completed prediction AI requested by the user.

## 15. Existing data providers

Current system has used:

- HaterPicks
- SockOdds
- The Odds API

SockOdds previously operated with:

- NBA only.
- Five-event collection limit.
- Twelve-hour refresh interval.
- Twelve-hour attempt cooldown.

Do not bypass provider limits unnecessarily.

The Odds API and other providers have credit limitations. Preserve existing credit protections.

## 16. Existing database files

Located under:

`~/Library/Application Support/sports-analytics`

Databases include:

- `paper.sqlite3`
- `notifications.sqlite3`
- `results_polling.sqlite3`
- `result_notifications.sqlite3`
- `system_health.sqlite3`
- `report_delivery.sqlite3`
- `v2/research23.sqlite3`
- `v2/paper_v2.sqlite3`
- `v3-01/forward.sqlite3`

Previous collector log files:

- `~/sports-analytics/data/logs/launchd-output.log`
- `~/sports-analytics/data/logs/launchd-error.log`

## 17. Existing live system issues

Last investigated on December 29, 2026.

Paper observations:

- Total observations: 1,476.
- Qualifying paper selections: 5.
- Settled selections: 2.
- Settled losses: 2.
- Pending selections: 3.

At one unit per selection, the two settled losses represented −2u.

Discord:

- Two qualifying notifications were successfully delivered.
- Three older SockOdds selections were below notification baseline ID 80.
- Their missing notifications were explained by the historical cutoff.
- Do not resend those old notifications as new selections.

Settlement warning:

- Key: `settlement.failure`.
- Severity: warning.
- Message: `settlement status: partial.`
- Previously associated with corrected-result review and pending SockOdds settlements.

Latest inspected settlement scan skipped three pending observations because the retry interval had not elapsed.

V2:

- Previously zero recorded picks in `paper_v2.sqlite3`.
- Some scans showed zero input rows and fresh markets.
- Cause was not fully established.

The live collector was operational, but settlement reliability and modelling coverage were not fully verified.

Do not mistake operational scheduling for validated prediction profitability.

## 18. Research approaches to investigate

These are proposed experiments, not completed results.

Probability models:

- Elo and modified Elo.
- Glicko-style ratings.
- Regularised logistic regression.
- Gradient-boosted decision trees.
- Random forests.
- Bayesian hierarchical models.
- Ensemble probability models.
- Sport-specific models.
- Market-calibrated probability models.

Historical features:

- Team strength.
- Opponent strength.
- Recent form.
- Rolling scoring margins.
- Offensive and defensive efficiency where available.
- Home advantage.
- Rest days.
- Schedule congestion.
- Back-to-back games.
- Season progression.
- Historical market probabilities.
- Bookmaker disagreement where contemporaneous prices exist.

Calibration:

- Brier score.
- Log loss.
- Reliability curves.
- Platt scaling.
- Isotonic regression.
- Calibration by sport and probability range.

All features must be available before the predicted event. Avoid using final scores, postgame statistics or future prices as pregame features.

NHL market definitions require particular attention because regulation-time and overtime-inclusive moneylines can have different outcome structures.

## 19. Required experimental methodology

Use reproducible chronological experiments.

1. Inspect and validate raw datasets.
2. Resolve team names, event IDs, dates and market definitions.
3. Remove duplicate records.
4. Separate completed games from future fixtures.
5. Validate historical odds.
6. Construct strictly pregame features.
7. Train models using only earlier observations.
8. Tune configurations on development periods.
9. Evaluate on separate chronological validation periods.
10. Calculate simulated returns using actual historical prices.
11. Compare against simple market and team-strength baselines.
12. Record complete results.
13. Reject unstable or overfitted models.
14. Save the research state.
15. Repeat with materially different architectures where justified.

Repeatedly resetting a model and optimising it against the same six-month window does not make that window unseen again.

Use walk-forward validation, nested chronological model selection and untouched holdouts wherever possible.

Do not use the final holdout repeatedly as an optimisation target.

## 20. Required output from every completed profitability experiment

Report:

- Experiment ID.
- Model architecture.
- Sports included.
- Markets included.
- Training period.
- Validation period.
- Number of configurations tested.
- Number of selections.
- Wins.
- Losses.
- Pushes or voids.
- Hit rate.
- Average historical odds.
- Total simulated stake.
- Net profit in units.
- ROI.
- Maximum drawdown.
- Monthly profit breakdown.
- Six-month total profit.
- Out-of-sample performance.
- Data limitations.
- Whether the model qualifies for further paper validation.

For decimal odds and fixed one-unit stakes:

- Winning selection: odds minus one.
- Losing selection: minus one.
- Void or push: zero, where the market rules support that settlement.

Net profit must not include returned stakes as profit.

Report fixed-unit results separately from variable-stake results.

## 21. Final deliverable

The eventual deliverable should be a tested, reproducible Python prediction engine compatible with the user's MacBook Air M2.

It should integrate safely with the existing system or run as an isolated replacement after validation.

Required capabilities:

- Automated data ingestion.
- Prediction generation.
- Probability estimation.
- Data freshness checks.
- Paper-selection logging.
- Duplicate prevention.
- Discord notifications.
- Automatic result settlement.
- Win/loss tracking.
- Profit and ROI reporting.
- Drawdown monitoring.
- Weekly performance reviews.
- Model versioning.
- Experiment checkpoints.
- Restart and recovery support.
- Provider credit protection.
- No automatic real-money betting.
- No fabricated selections.
- Ability to return no selection when the data is insufficient.

Do not overwrite the current installation without backups and verification.

## 22. User preferences

The user wants direct, practical work rather than repeated explanations of what will be done.

They have repeatedly requested that the AI continue experimenting and report actual results.

They are comfortable allowing changes to the research architecture.

They want the completed engine to be usable on their Mac.

They do not want unnecessary paid services or subscriptions.

They prefer consolidated instructions and minimal unnecessary Terminal commands.

They want research files saved so development can continue in another conversation.

## 23. Current project status

Raw historical data: obtained.

Original Astra research: partially recovered and audited.

Baseline modelling: completed as reported.

Initial profitability experiments: completed as reported.

Highest previously reported six-month profit: +65.34u, not independently established as robust.

Latest completed GPT-6.2 retrospective profit: +13.86u.

Latest chronologically selected validation result: −16.29u.

Target: +250u over six months.

Target achieved: NO.

Validated production replacement: NOT READY.

No new profitable architecture was completed after Experiment 002.

Some previous assistant-reported data inventories and experimental results should be verified from the actual CSV files and source code.

## 24. Immediate instruction to the next AI

Do not begin by giving another lengthy research plan or asking for data that has already been uploaded.

Inspect the supplied files and execute a new computational research batch.

Prioritise genuinely new probability architectures, chronological validation and realistic simulated profitability calculations.

Save the code, model configuration, predictions and experimental results.

Report the actual highest six-month profit, hit rate, ROI and independent validation performance achieved in the new batch.

Continue from the existing research rather than restarting the conversation.

The goal remains +250u over six months, but do not manufacture the result or claim success without sufficient evidence.
