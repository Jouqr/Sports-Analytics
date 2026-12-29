"""Paths and pre-registered experiment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
STATE = Path(os.environ.get("SPORTS_AI_STATE", ROOT / "state"))

EXPERIMENT = "EXP-003"
TARGET_UNITS = 250.0

# Pre-registered evaluation protocol. Changing any of these requires a new EXPERIMENT id.
FIRST_PREDICTED_PERIOD = "2015H1"
FIRST_SELECTED_PERIOD = "2018H1"
LAST_DEVELOPMENT_PERIOD = "2025H2"
HOLDOUT_PERIODS = ("2026H1", "2026H2")
EV_THRESHOLDS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08)
ODDS_CAPS = (3.0, 6.0, 15.0)
MIN_PRIOR_SELECTIONS = 150
MIN_PRIOR_T = 1.0
MIN_TRAIN_ROWS = 1500

SOCCER_LEAGUES = (
    "E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D1", "D2",
    "I1", "I2", "SP1", "SP2", "F1", "F2", "N1", "B1", "P1", "T1", "G1",
)
SOCCER_FIRST_SEASON = 2012
TENNIS_FIRST_YEAR = 2010
NHL_FIRST_SEASON = 2012

# Elo step, home advantage (Elo points), form smoothing, starting score per side.
SPORTS = {
    "soccer": {"k": 18.0, "home": 60.0, "alpha": 0.10, "base": 1.3},
    "tennis": {"k": 28.0, "home": 0.0, "alpha": 0.10, "base": 1.2},
    "nba": {"k": 9.0, "home": 80.0, "alpha": 0.08, "base": 97.0},
    "nhl": {"k": 6.0, "home": 35.0, "alpha": 0.06, "base": 2.8},
    "ncaa": {"k": 14.0, "home": 90.0, "alpha": 0.12, "base": 69.0},
    "nfl": {"k": 16.0, "home": 45.0, "alpha": 0.15, "base": 21.0},
}

SEGMENTS = {
    "soccer": ("1x2", "total", "handicap"),
    "tennis": ("moneyline",),
    "nba": ("moneyline",),
    "nhl": ("1x2",),
    "ncaa": ("moneyline",),
    "nfl": ("moneyline", "handicap", "total"),
}
