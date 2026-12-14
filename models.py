"""Modest LightGBM quantile models for real MP Tender bid ratios."""
import numpy as np
import pandas as pd
import re
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import SEED


CATEGORICAL = ["category", "organization_chain"]
NUMERIC = [
    "log_estimated_value",
    "fin_year",
    "month",
    "published_date_missing",
    "history_category_ratio_median",
]


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                NUMERIC,
            ),
        ]
    )


def matrix(transformer: ColumnTransformer, data: pd.DataFrame) -> pd.DataFrame:
    values = transformer.transform(data)
    names = [
        re.sub(r"[^A-Za-z0-9_]", "_", name)
        for name in transformer.get_feature_names_out()
    ]
    return pd.DataFrame(values, index=data.index, columns=names)


def model(alpha: float) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=80,
        num_leaves=7,
        learning_rate=0.05,
        reg_lambda=2.0,
        min_child_samples=5,
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
    )


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    transformer = preprocessor().fit(train[CATEGORICAL + NUMERIC])
    x_train = matrix(transformer, train[CATEGORICAL + NUMERIC])
    x_test = matrix(transformer, test[CATEGORICAL + NUMERIC])

    predictions = pd.DataFrame(index=test.index)
    models = {}
    for alpha in [0.1, 0.5, 0.9]:
        fitted = model(alpha)
        fitted.fit(x_train, train["bid_ratio"])
        models[alpha] = fitted
        predictions[f"ratio_lgbm_q{int(alpha * 100):02d}"] = fitted.predict(x_test)

    train_q50 = models[0.5].predict(x_train)
    calibration = float(
        np.quantile(np.abs(train["bid_ratio"] - train_q50), 0.80)
    )
    predictions["ratio_lgbmcal_q10"] = (
        predictions["ratio_lgbm_q10"] - calibration
    )
    predictions["ratio_lgbmcal_q50"] = predictions["ratio_lgbm_q50"]
    predictions["ratio_lgbmcal_q90"] = (
        predictions["ratio_lgbm_q90"] + calibration
    )

    artifacts = {
        "models": models,
        "transformer": transformer,
        "x_train": x_train,
        "calibration": calibration,
        "params": {
            "n_estimators": 80,
            "num_leaves": 7,
            "learning_rate": 0.05,
        },
    }
    return predictions, artifacts
