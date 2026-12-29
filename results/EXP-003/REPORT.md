# EXP-003: walk-forward value models

1,350 configurations, 26,460 configuration-period backtests. Fixed one-unit stakes unless stated.

- Models: normalised market baseline, Elo/form ratings, regularised logistic, monotonic gradient boosting, logistic-boosting ensemble.
- Sports and markets: nba:moneyline, ncaa:moneyline, nfl:handicap, nfl:moneyline, nfl:total, nhl:1x2, soccer:1x2, soccer:handicap, soccer:total, tennis:moneyline.
- Every model was refitted before each half-year using earlier games only. Predictions start 2015H1; selection starts 2018H1.
- Holdout 2026H1, 2026H2 was scored once with rules frozen on data to 2025H2.
- NCAA selections from the 2025-26 season onward are excluded from every total below. This was decided after the holdout was scored, because the source's average price for those games predicts the result (`ncaa_average_check.csv`). The original scores are under "As originally scored".

## Single price: bet365 where recorded, otherwise the bookmaker average (NBA, NHL, NFL)

### Six-month results, rules chosen from earlier periods only

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018H1 | 516 | 155 | 359 | 2 | 30.16% | 3.46 | 516 | -51.56u | -9.99% | 71.35 | -0.40% |
| 2018H2 | 636 | 236 | 392 | 8 | 37.58% | 3.20 | 636 | +23.13u | 3.64% | 34.32 | 0.85% |
| 2019H1 | 550 | 177 | 371 | 2 | 32.30% | 3.98 | 550 | +50.84u | 9.24% | 47.99 | 1.50% |
| 2019H2 | 882 | 372 | 501 | 9 | 42.61% | 2.80 | 882 | +34.70u | 3.93% | 32.89 | 0.96% |
| 2020H1 | 423 | 151 | 268 | 4 | 36.04% | 3.52 | 423 | +14.77u | 3.49% | 15.60 | 1.49% |
| 2020H2 | 1,145 | 495 | 609 | 41 | 44.84% | 2.51 | 1,145 | -31.87u | -2.78% | 51.34 | -0.09% |
| 2021H1 | 793 | 327 | 457 | 9 | 41.71% | 3.17 | 793 | -29.88u | -3.77% | 44.66 | 1.81% |
| 2021H2 | 961 | 407 | 535 | 19 | 43.21% | 2.74 | 961 | +19.10u | 1.99% | 47.51 | -0.99% |
| 2022H1 | 818 | 423 | 351 | 44 | 54.65% | 2.11 | 818 | +45.04u | 5.51% | 21.19 | -0.40% |
| 2022H2 | 552 | 278 | 252 | 22 | 52.45% | 2.17 | 552 | +14.64u | 2.65% | 19.12 | 4.62% |
| 2023H1 | 569 | 280 | 268 | 21 | 51.09% | 2.27 | 569 | +16.45u | 2.89% | 16.68 | 2.54% |
| 2023H2 | 684 | 312 | 356 | 16 | 46.71% | 2.42 | 684 | +13.28u | 1.94% | 15.63 | 0.18% |
| 2024H1 | 681 | 306 | 358 | 17 | 46.08% | 2.43 | 681 | +6.67u | 0.98% | 30.68 | -0.24% |
| 2024H2 | 506 | 219 | 282 | 5 | 43.71% | 2.67 | 506 | +3.40u | 0.67% | 23.95 | 0.23% |
| 2025H1 | 566 | 244 | 305 | 17 | 44.44% | 2.59 | 566 | +21.44u | 3.79% | 39.13 | -1.36% |
| 2025H2 | 287 | 115 | 160 | 12 | 41.82% | 2.47 | 287 | -25.09u | -8.74% | 34.88 | -1.72% |
| 2026H1 HOLDOUT | 231 | 108 | 115 | 8 | 48.43% | 2.35 | 231 | +6.54u | 2.83% | 15.62 | 2.98% |
| 2026H2 HOLDOUT | 141 | 72 | 67 | 2 | 51.80% | 2.27 | 141 | +8.64u | 6.13% | 26.82 | -0.10% |
| Development total | 10,569 | 4497 | 5824 | 248 | 43.57% | 2.75 | 10,569 | +125.08u | 1.18% | 91.62 | 0.43% |
| Holdout total | 372 | 180 | 182 | 10 | 49.72% | 2.32 | 372 | +15.18u | 4.08% | 29.56 | 2.03% |

### As originally scored, including the invalid NCAA prices (not a valid result)

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026H1 | 329 | 183 | 138 | 8 | 57.01% | 2.29 | 329 | +60.40u | 18.36% | 15.62 | 2.98% |
| 2026H2 | 141 | 72 | 67 | 2 | 51.80% | 2.27 | 141 | +8.64u | 6.13% | 26.82 | -0.10% |
| Total | 470 | 255 | 205 | 10 | 55.43% | 2.28 | 470 | +69.04u | 14.69% | 29.56 | 2.03% |

### Holdout by segment

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nfl:moneyline | 3 | 1 | 2 | 0 | 33.33% | 2.44 | 3 | -0.37u | -12.33% | 2.00 | n/a |
| soccer:1x2 | 38 | 12 | 26 | 0 | 31.58% | 3.95 | 38 | -0.23u | -0.61% | 11.14 | 2.22% |
| soccer:handicap | 5 | 3 | 1 | 1 | 75.00% | 1.93 | 5 | +1.39u | 27.80% | 1.00 | -5.01% |
| tennis:moneyline | 326 | 164 | 153 | 9 | 51.74% | 2.13 | 326 | +14.39u | 4.41% | 24.50 | n/a |

### Holdout monthly profit

| Month | Selections | Net profit |
|---|---|---|
| 2026-01 | 41 | +3.44u |
| 2026-02 | 38 | -3.44u |
| 2026-03 | 33 | +7.68u |
| 2026-04 | 51 | -5.49u |
| 2026-05 | 33 | -0.24u |
| 2026-06 | 35 | +4.59u |
| 2026-07 | 34 | -2.59u |
| 2026-08 | 36 | -13.67u |
| 2026-09 | 20 | -2.27u |
| 2026-10 | 36 | +27.22u |
| 2026-11 | 10 | -1.08u |
| 2026-12 | 5 | +1.03u |

### Holdout uncertainty (day-level bootstrap)

| Period | 5th percentile | 95th percentile | P(profit) | P(at least +250u) |
|---|---|---|---|---|
| 2026H1 | -21.36u | +35.11u | 64.66% | 0.00% |
| 2026H2 | -16.22u | +34.89u | 71.84% | 0.00% |

### Variable-stake benchmark on holdout (quarter Kelly, 2% cap per selection)

Bankroll 100u to 100.0u, staked 257u, ROI 0.01%, maximum drawdown 18.74%, largest daily exposure 5.9u.

Best retrospective single configuration (not evidence of future profit): soccer:1x2 logistic, EV > 0.0, odds <= 15.0, 2019H1: +108.29u from 973 selections.

## Best recorded price across bookmakers (needs accounts at all of them)

### Six-month results, rules chosen from earlier periods only

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018H1 | 3,917 | 1969 | 1885 | 63 | 51.09% | 2.11 | 3,917 | +40.73u | 1.04% | 29.93 | -0.12% |
| 2018H2 | 2,064 | 1033 | 952 | 79 | 52.04% | 2.06 | 2,064 | -40.36u | -1.96% | 56.82 | 6.61% |
| 2019H1 | 1,393 | 750 | 590 | 53 | 55.97% | 2.09 | 1,393 | +134.91u | 9.68% | 14.57 | 1.34% |
| 2019H2 | 3,560 | 1591 | 1909 | 60 | 45.46% | 2.53 | 3,560 | +62.08u | 1.74% | 72.52 | 0.39% |
| 2020H1 | 2,260 | 1004 | 1218 | 38 | 45.18% | 2.61 | 2,260 | +94.53u | 4.18% | 29.74 | 0.70% |
| 2020H2 | 3,259 | 1465 | 1774 | 20 | 45.23% | 2.66 | 3,259 | +114.02u | 3.50% | 65.76 | 0.81% |
| 2021H1 | 4,443 | 2135 | 2250 | 58 | 48.69% | 2.51 | 4,443 | +258.62u | 5.82% | 23.90 | 0.51% |
| 2021H2 | 4,024 | 1825 | 2157 | 42 | 45.83% | 2.63 | 4,024 | +140.06u | 3.48% | 58.44 | 0.21% |
| 2022H1 | 4,220 | 2079 | 2072 | 69 | 50.08% | 2.50 | 4,220 | +326.61u | 7.74% | 51.54 | 1.07% |
| 2022H2 | 3,113 | 1386 | 1684 | 43 | 45.15% | 2.62 | 3,113 | +83.00u | 2.67% | 53.91 | 0.37% |
| 2023H1 | 3,194 | 1478 | 1658 | 58 | 47.13% | 2.48 | 3,194 | +106.30u | 3.33% | 47.54 | 0.32% |
| 2023H2 | 2,828 | 1355 | 1443 | 30 | 48.43% | 2.43 | 2,828 | +104.43u | 3.69% | 64.28 | 0.11% |
| 2024H1 | 2,743 | 1310 | 1404 | 29 | 48.27% | 2.48 | 2,743 | +136.42u | 4.97% | 27.12 | -0.32% |
| 2024H2 | 2,289 | 1004 | 1266 | 19 | 44.23% | 2.64 | 2,289 | +22.03u | 0.96% | 38.73 | -0.16% |
| 2025H1 | 2,505 | 1117 | 1356 | 32 | 45.17% | 2.64 | 2,505 | +95.11u | 3.80% | 38.09 | -0.13% |
| 2025H2 | 1,320 | 559 | 748 | 13 | 42.77% | 2.68 | 1,320 | +14.80u | 1.12% | 49.69 | -1.12% |
| 2026H1 HOLDOUT | 839 | 358 | 471 | 10 | 43.18% | 2.72 | 839 | +24.48u | 2.92% | 29.52 | 1.01% |
| 2026H2 HOLDOUT | 480 | 197 | 273 | 10 | 41.91% | 2.61 | 480 | -7.39u | -1.54% | 27.67 | 0.08% |
| Development total | 47,132 | 22060 | 24366 | 706 | 47.52% | 2.49 | 47,132 | +1693.28u | 3.59% | 74.14 | 0.29% |
| Holdout total | 1,319 | 555 | 744 | 20 | 42.73% | 2.68 | 1,319 | +17.08u | 1.30% | 29.52 | 0.64% |

### As originally scored, including the invalid NCAA prices (not a valid result)

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026H1 | 954 | 443 | 501 | 10 | 46.93% | 2.63 | 954 | +74.75u | 7.84% | 21.96 | 1.01% |
| 2026H2 | 480 | 197 | 273 | 10 | 41.91% | 2.61 | 480 | -7.39u | -1.54% | 27.67 | 0.08% |
| Total | 1,434 | 640 | 774 | 20 | 45.26% | 2.63 | 1,434 | +67.37u | 4.70% | 27.67 | 0.64% |

### Holdout by segment

|  | Selections | Wins | Losses | Voids | Hit rate | Avg odds | Stake (u) | Net profit | ROI | Max drawdown (u) | Avg CLV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| soccer:1x2 | 805 | 329 | 476 | 0 | 40.87% | 3.00 | 805 | +38.98u | 4.84% | 20.14 | 0.26% |
| soccer:handicap | 27 | 8 | 18 | 1 | 30.77% | 2.17 | 27 | -8.32u | -30.83% | 8.40 | 9.10% |
| soccer:total | 42 | 17 | 25 | 0 | 40.48% | 2.13 | 42 | -8.75u | -20.83% | 9.42 | 6.05% |
| tennis:moneyline | 445 | 201 | 225 | 19 | 47.18% | 2.19 | 445 | -4.82u | -1.08% | 25.67 | n/a |

### Holdout monthly profit

| Month | Selections | Net profit |
|---|---|---|
| 2026-01 | 198 | -0.56u |
| 2026-02 | 163 | -5.44u |
| 2026-03 | 119 | +0.39u |
| 2026-04 | 192 | +20.57u |
| 2026-05 | 118 | -0.86u |
| 2026-06 | 49 | +10.38u |
| 2026-07 | 36 | -3.82u |
| 2026-08 | 125 | -12.06u |
| 2026-09 | 108 | +16.13u |
| 2026-10 | 118 | +7.13u |
| 2026-11 | 59 | -10.48u |
| 2026-12 | 34 | -4.29u |

### Holdout uncertainty (day-level bootstrap)

| Period | 5th percentile | 95th percentile | P(profit) | P(at least +250u) |
|---|---|---|---|---|
| 2026H1 | -38.80u | +88.48u | 73.32% | 0.00% |
| 2026H2 | -55.54u | +40.84u | 41.38% | 0.00% |

### Variable-stake benchmark on holdout (quarter Kelly, 2% cap per selection)

Bankroll 100u to 112.5u, staked 1115u, ROI 1.12%, maximum drawdown 35.87%, largest daily exposure 23.6u.

Best retrospective single configuration (not evidence of future profit): soccer:1x2 ensemble, EV > 0.0, odds <= 15.0, 2015H1: +296.38u from 3,745 selections.

## Holdout calibration (lower is better)

| Segment | Period | Model | Brier | Log loss |
|---|---|---|---|---|
| soccer:1x2 | 2026H1 | market | 0.19891 | 0.58347 |
| soccer:1x2 | 2026H1 | ratings | 0.20284 | 0.59289 |
| soccer:1x2 | 2026H1 | logistic | 0.19869 | 0.58285 |
| soccer:1x2 | 2026H1 | boosted | 0.19871 | 0.58286 |
| soccer:1x2 | 2026H1 | ensemble | 0.19868 | 0.58280 |
| soccer:1x2 | 2026H2 | market | 0.19689 | 0.57903 |
| soccer:1x2 | 2026H2 | ratings | 0.20133 | 0.58934 |
| soccer:1x2 | 2026H2 | logistic | 0.19670 | 0.57850 |
| soccer:1x2 | 2026H2 | boosted | 0.19682 | 0.57881 |
| soccer:1x2 | 2026H2 | ensemble | 0.19674 | 0.57859 |
| soccer:total | 2026H1 | market | 0.24327 | 0.67936 |
| soccer:total | 2026H1 | ratings | 0.24723 | 0.68754 |
| soccer:total | 2026H1 | logistic | 0.24329 | 0.67938 |
| soccer:total | 2026H1 | boosted | 0.24391 | 0.68073 |
| soccer:total | 2026H1 | ensemble | 0.24353 | 0.67992 |
| soccer:total | 2026H2 | market | 0.23771 | 0.66801 |
| soccer:total | 2026H2 | ratings | 0.24201 | 0.67691 |
| soccer:total | 2026H2 | logistic | 0.23777 | 0.66813 |
| soccer:total | 2026H2 | boosted | 0.23793 | 0.66850 |
| soccer:total | 2026H2 | ensemble | 0.23779 | 0.66819 |
| soccer:handicap | 2026H1 | market | 0.24959 | 0.69232 |
| soccer:handicap | 2026H1 | ratings | 0.25000 | 0.69315 |
| soccer:handicap | 2026H1 | logistic | 0.24954 | 0.69221 |
| soccer:handicap | 2026H1 | boosted | 0.24946 | 0.69208 |
| soccer:handicap | 2026H1 | ensemble | 0.24946 | 0.69206 |
| soccer:handicap | 2026H2 | market | 0.24891 | 0.69097 |
| soccer:handicap | 2026H2 | ratings | 0.25017 | 0.69349 |
| soccer:handicap | 2026H2 | logistic | 0.24920 | 0.69154 |
| soccer:handicap | 2026H2 | boosted | 0.24888 | 0.69091 |
| soccer:handicap | 2026H2 | ensemble | 0.24901 | 0.69116 |
| tennis:moneyline | 2026H1 | market | 0.19796 | 0.57883 |
| tennis:moneyline | 2026H1 | ratings | 0.21305 | 0.61282 |
| tennis:moneyline | 2026H1 | logistic | 0.19711 | 0.57677 |
| tennis:moneyline | 2026H1 | boosted | 0.19762 | 0.57770 |
| tennis:moneyline | 2026H1 | ensemble | 0.19729 | 0.57704 |
| tennis:moneyline | 2026H2 | market | 0.20297 | 0.58999 |
| tennis:moneyline | 2026H2 | ratings | 0.21312 | 0.61341 |
| tennis:moneyline | 2026H2 | logistic | 0.20247 | 0.58854 |
| tennis:moneyline | 2026H2 | boosted | 0.20283 | 0.58907 |
| tennis:moneyline | 2026H2 | ensemble | 0.20259 | 0.58865 |
| nba:moneyline | 2026H1 | market | 0.18807 | 0.55568 |
| nba:moneyline | 2026H1 | ratings | 0.19814 | 0.58236 |
| nba:moneyline | 2026H1 | logistic | 0.18830 | 0.55624 |
| nba:moneyline | 2026H1 | boosted | 0.19026 | 0.56109 |
| nba:moneyline | 2026H1 | ensemble | 0.18917 | 0.55840 |
| nba:moneyline | 2026H2 | market | 0.23914 | 0.67057 |
| nba:moneyline | 2026H2 | ratings | 0.28937 | 0.80287 |
| nba:moneyline | 2026H2 | logistic | 0.24043 | 0.67359 |
| nba:moneyline | 2026H2 | boosted | 0.23786 | 0.66800 |
| nba:moneyline | 2026H2 | ensemble | 0.23904 | 0.67054 |
| nhl:1x2 | 2026H1 | market | 0.21330 | 0.61637 |
| nhl:1x2 | 2026H1 | ratings | 0.21436 | 0.61888 |
| nhl:1x2 | 2026H1 | logistic | 0.21399 | 0.61782 |
| nhl:1x2 | 2026H1 | boosted | 0.21428 | 0.61847 |
| nhl:1x2 | 2026H1 | ensemble | 0.21403 | 0.61791 |
| ncaa:moneyline | 2026H1 | market | 0.19302 | 0.56555 |
| ncaa:moneyline | 2026H1 | ratings | 0.20227 | 0.58832 |
| ncaa:moneyline | 2026H1 | logistic | 0.19308 | 0.56470 |
| ncaa:moneyline | 2026H1 | boosted | 0.19094 | 0.55953 |
| ncaa:moneyline | 2026H1 | ensemble | 0.19189 | 0.56178 |
| nfl:moneyline | 2026H1 | market | 0.19510 | 0.56585 |
| nfl:moneyline | 2026H1 | ratings | 0.20958 | 0.60831 |
| nfl:moneyline | 2026H1 | logistic | 0.19616 | 0.56803 |
| nfl:moneyline | 2026H1 | boosted | 0.18711 | 0.54904 |
| nfl:moneyline | 2026H1 | ensemble | 0.19120 | 0.55720 |
| nfl:moneyline | 2026H2 | market | 0.20926 | 0.60660 |
| nfl:moneyline | 2026H2 | ratings | 0.21513 | 0.61637 |
| nfl:moneyline | 2026H2 | logistic | 0.20830 | 0.60398 |
| nfl:moneyline | 2026H2 | boosted | 0.21408 | 0.61931 |
| nfl:moneyline | 2026H2 | ensemble | 0.21075 | 0.61042 |
| nfl:handicap | 2026H1 | market | 0.24832 | 0.68978 |
| nfl:handicap | 2026H1 | ratings | 0.25360 | 0.70037 |
| nfl:handicap | 2026H1 | logistic | 0.25275 | 0.69867 |
| nfl:handicap | 2026H1 | boosted | 0.25830 | 0.70989 |
| nfl:handicap | 2026H1 | ensemble | 0.25520 | 0.70358 |
| nfl:handicap | 2026H2 | market | 0.24924 | 0.69162 |
| nfl:handicap | 2026H2 | ratings | 0.25091 | 0.69497 |
| nfl:handicap | 2026H2 | logistic | 0.25036 | 0.69387 |
| nfl:handicap | 2026H2 | boosted | 0.25334 | 0.69992 |
| nfl:handicap | 2026H2 | ensemble | 0.25140 | 0.69595 |
| nfl:total | 2026H1 | market | 0.24705 | 0.68724 |
| nfl:total | 2026H1 | ratings | 0.25169 | 0.69654 |
| nfl:total | 2026H1 | logistic | 0.25068 | 0.69451 |
| nfl:total | 2026H1 | boosted | 0.25026 | 0.69366 |
| nfl:total | 2026H1 | ensemble | 0.24973 | 0.69261 |
| nfl:total | 2026H2 | market | 0.24996 | 0.69307 |
| nfl:total | 2026H2 | ratings | 0.24976 | 0.69267 |
| nfl:total | 2026H2 | logistic | 0.24974 | 0.69263 |
| nfl:total | 2026H2 | boosted | 0.24550 | 0.68413 |
| nfl:total | 2026H2 | ensemble | 0.24706 | 0.68726 |

## Frozen rules

| Segment and track | Model | Min EV | Max odds | Prior selections | Prior profit | Prior t |
|---|---|---|---|---|---|---|
| nba:moneyline / single | ABSTAIN |  |  |  |  |  |
| nba:moneyline / best | ABSTAIN |  |  |  |  |  |
| ncaa:moneyline / single | market | 0.0 | 3.0 | 280 | +24.61u | 1.25 |
| ncaa:moneyline / best | market | 0.02 | 3.0 | 259 | +45.22u | 2.65 |
| nfl:handicap / single | ABSTAIN |  |  |  |  |  |
| nfl:handicap / best | ABSTAIN |  |  |  |  |  |
| nfl:moneyline / single | logistic | 0.02 | 3.0 | 523 | +44.71u | 1.77 |
| nfl:moneyline / best | ABSTAIN |  |  |  |  |  |
| nfl:total / single | ABSTAIN |  |  |  |  |  |
| nfl:total / best | ABSTAIN |  |  |  |  |  |
| nhl:1x2 / single | ABSTAIN |  |  |  |  |  |
| nhl:1x2 / best | ABSTAIN |  |  |  |  |  |
| soccer:1x2 / single | ensemble | 0.02 | 6.0 | 7489 | +237.23u | 1.73 |
| soccer:1x2 / best | logistic | 0.01 | 6.0 | 50049 | +1835.19u | 6.06 |
| soccer:handicap / single | ensemble | 0.03 | 6.0 | 1417 | +71.47u | 2.13 |
| soccer:handicap / best | market | 0.03 | 3.0 | 764 | +84.59u | 3.22 |
| soccer:total / single | ABSTAIN |  |  |  |  |  |
| soccer:total / best | logistic | 0.03 | 6.0 | 4575 | +217.53u | 3.34 |
| tennis:moneyline / single | ensemble | 0.01 | 3.0 | 4540 | +274.41u | 4.19 |
| tennis:moneyline / best | ensemble | 0.03 | 3.0 | 13633 | +911.02u | 7.91 |
