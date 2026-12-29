"""Probability models. Each is fitted per sport and market on earlier games only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import logit

RATING_FEATURES = ["f_elo", "f_form", "f_margin", "f_total", "f_rest", "f_load", "f_extra", "f_even",
                   "f_sign", "f_draw", "f_exp"]
FEATURES = ["f_mkt", "f_b365", "f_pin", "f_spread"] + RATING_FEATURES
MODELS = ("market", "ratings", "logistic", "boosted", "ensemble")
HALF_LIFE_DAYS = 5 * 365


def fit(train):
    train = train[train["weight"] > 0]
    age = (train["date"].max() - train["date"]).dt.days.to_numpy()
    w = train["weight"].to_numpy() * 0.5 ** (age / HALF_LIFE_DAYS)
    y = train["win"].to_numpy().astype(int)

    def linear(cols, c):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
        return m.fit(train[cols].to_numpy(), y, logisticregression__sample_weight=w)

    boosted = HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=200, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=10.0,
        monotonic_cst=[1] + [0] * (len(FEATURES) - 1), early_stopping=False, random_state=7,
    ).fit(train[FEATURES].to_numpy(), y, sample_weight=w)
    return {"ratings": linear(RATING_FEATURES, 0.1), "logistic": linear(FEATURES, 0.05), "boosted": boosted}


def predict(models, df):
    """Probabilities per model, normalised so each event's outcomes sum to one."""
    p = pd.DataFrame(index=df.index)
    p["market"] = df["q_avg"]
    p["ratings"] = models["ratings"].predict_proba(df[RATING_FEATURES].to_numpy())[:, 1]
    x = df[FEATURES].to_numpy()
    p["logistic"] = models["logistic"].predict_proba(x)[:, 1]
    p["boosted"] = models["boosted"].predict_proba(x)[:, 1]
    p["ensemble"] = 1 / (1 + np.exp(-(logit(p["logistic"]) + logit(p["boosted"])) / 2))
    return p / p.groupby(df["ek"]).transform("sum")
