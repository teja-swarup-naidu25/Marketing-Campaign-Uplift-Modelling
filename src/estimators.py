"""S-, T-, and X-Learner estimators for randomized email treatments."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, CONTROL


def _preprocessor(categorical_features=None):
    cats = list(CATEGORICAL_FEATURES if categorical_features is None else categorical_features)
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=15))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, cats)
    ], remainder="drop")


def _classifier_pipeline(kind: str, add_treatment: bool = False):
    cats = list(CATEGORICAL_FEATURES)
    if add_treatment:
        cats = cats + ["_treatment"]
    if kind == "logistic":
        model = LogisticRegression(C=0.8, max_iter=1000, solver="lbfgs")
    elif kind == "random_forest":
        model = RandomForestClassifier(
            n_estimators=160, max_depth=10, min_samples_leaf=70,
            max_features=0.9, n_jobs=-1, random_state=42,
            class_weight=None
        )
    else:
        raise ValueError(f"Unknown classifier kind: {kind}")
    return Pipeline([("preprocessor", _preprocessor(cats)), ("model", model)])


def _regressor_pipeline():
    return Pipeline([
        ("preprocessor", _preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=60, max_depth=8, min_samples_leaf=120,
            max_features=0.9, n_jobs=-1, random_state=42
        ))
    ])


class SLearner:
    """One outcome model with treatment assignment included as a feature."""
    def __init__(self, treatment: str, kind="logistic", control=CONTROL):
        self.treatment, self.control, self.kind = treatment, control, kind
        self.model = _classifier_pipeline(kind, add_treatment=True)

    def fit(self, X, treatment, y):
        frame = X.copy()
        frame["_treatment"] = np.where(np.asarray(treatment) == self.treatment, self.treatment, self.control)
        self.model.fit(frame, y)
        return self

    def predict_uplift(self, X):
        xt = X.copy(); xt["_treatment"] = self.treatment
        xc = X.copy(); xc["_treatment"] = self.control
        return self.model.predict_proba(xt)[:, 1] - self.model.predict_proba(xc)[:, 1]


class TLearner:
    """Two outcome models: one trained on the treatment arm and one on control."""
    def __init__(self, treatment: str, kind="logistic", control=CONTROL):
        self.treatment, self.control, self.kind = treatment, control, kind
        self.model_t = _classifier_pipeline(kind)
        self.model_c = _classifier_pipeline(kind)

    def fit(self, X, treatment, y):
        treatment = np.asarray(treatment)
        mt, mc = treatment == self.treatment, treatment == self.control
        if mt.sum() == 0 or mc.sum() == 0:
            raise ValueError("Both treatment and control observations are required.")
        self.model_t.fit(X.loc[mt], np.asarray(y)[mt])
        self.model_c.fit(X.loc[mc], np.asarray(y)[mc])
        return self

    def predict_potential_outcomes(self, X):
        return self.model_t.predict_proba(X)[:, 1], self.model_c.predict_proba(X)[:, 1]

    def predict_uplift(self, X):
        pt, pc = self.predict_potential_outcomes(X)
        return pt - pc


class XLearner:
    """X-Learner with cross-arm pseudo-outcomes and random-forest effect models."""
    def __init__(self, treatment: str, control=CONTROL):
        self.treatment, self.control = treatment, control
        self.model_t = _classifier_pipeline("logistic")
        self.model_c = _classifier_pipeline("logistic")
        self.effect_t = _regressor_pipeline()
        self.effect_c = _regressor_pipeline()
        self.propensity = None

    def fit(self, X, treatment, y):
        treatment = np.asarray(treatment)
        yt = np.asarray(y, dtype=float)
        mt, mc = treatment == self.treatment, treatment == self.control
        if mt.sum() == 0 or mc.sum() == 0:
            raise ValueError("Both treatment and control observations are required.")
        Xt, Xc = X.loc[mt], X.loc[mc]
        y_t, y_c = yt[mt], yt[mc]

        # Opposite-arm outcome models generate counterfactual predictions.
        self.model_t.fit(Xt, y_t)
        self.model_c.fit(Xc, y_c)
        mu0_for_t = self.model_c.predict_proba(Xt)[:, 1]
        mu1_for_c = self.model_t.predict_proba(Xc)[:, 1]

        # Imputed individual treatment effects.
        d_t = y_t - mu0_for_t
        d_c = mu1_for_c - y_c
        self.effect_t.fit(Xt, d_t)
        self.effect_c.fit(Xc, d_c)

        # Randomized allocation propensity estimated from training arm proportions.
        self.propensity = float(mt.sum() / (mt.sum() + mc.sum()))
        return self

    def predict_uplift(self, X):
        tau_t = self.effect_t.predict(X)
        tau_c = self.effect_c.predict(X)
        # X-Learner blend: e * tau_control + (1-e) * tau_treated.
        return self.propensity * tau_c + (1.0 - self.propensity) * tau_t


def make_model(name: str, treatment: str):
    if name == "S-Learner (Logistic Regression)":
        return SLearner(treatment, kind="logistic")
    if name == "T-Learner (Logistic Regression)":
        return TLearner(treatment, kind="logistic")
    if name == "T-Learner (Random Forest)":
        return TLearner(treatment, kind="random_forest")
    if name == "X-Learner (Random Forest effects)":
        return XLearner(treatment)
    raise ValueError(f"Unknown model: {name}")


MODEL_NAMES = [
    "S-Learner (Logistic Regression)",
    "T-Learner (Logistic Regression)",
    "T-Learner (Random Forest)",
    "X-Learner (Random Forest effects)",
]
